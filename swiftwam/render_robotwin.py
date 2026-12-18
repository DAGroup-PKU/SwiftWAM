"""RoboTwin 2.0 (embodiment aloha_agilex) data pipeline. Runs inside a RoboTwin environment: upstream RoboTwin at ea8b211,
source tree at $ROBOTWIN_ROOT.

  # clean demonstrations: RoboTwin's collection procedure (seeds from 0, the first 50 expert successes per task), parallel over
  # seeds (continues an existing seed.txt; dispatches seeds in ascending order):
  python -m swiftwam.render_robotwin collect --tasks <task ...> --workers 10
  # data root (meta / h5 / instruction tables / src_h5.json) from the clean HDF5 + the 3D-DR npz of swiftwam.datagen.rt_dr3:
  python -m swiftwam.render_robotwin root --out <root> --clean_root $ROBOTWIN_ROOT/data/demo_clean \
      --dr_root "$ROBOTWIN_ROOT/data|<dr npz root>" --tasks all --P 4
  # clean-only view of that root (no copy):
  python -m swiftwam.render_robotwin clean --src <root> --out <clean root> --encoder dinov2_vits14 --views wl,wr --name hwf

Alignment: RoboTwin stores one frame every 15 simulator steps (16.7 Hz); in the HDF5, state[t] is the qpos of frame t (14 = left
arm 6 + left gripper + right arm 6 + right gripper, the take_action order) and action[t] = state[t+1] (next waypoint).
stride 2 -> 8.3 Hz: our frame k = raw frame 2k; a_{2k}, a_{2k+1} are executed between frames k and k+1.
Images: head / wrist 320x240 -> 256x256 (cv2 INTER_AREA, non-uniform stretch, full field of view); use the same to256 on the observations at inference.
Ray-tracing denoiser: RoboTwin hard-codes SAPIEN's "oidn", which does not run on some recent GPUs (the renders are then not
denoised); with $RT_DENOISER set (scripts/data_robotwin.sh: optix) the workers use that denoiser instead (rt_path).
"""
import argparse
import fcntl
import glob
import json
import multiprocessing as mp
import os
import random
import shutil
import sys
import tempfile
import time

import numpy as np

RT = os.path.abspath(os.path.expanduser(os.environ.get("ROBOTWIN_ROOT", "RoboTwin")))
EMB = "aloha_agilex"
SUITE = "robotwin"
CAMS = {"rgb": "cam_head", "wl": "cam_left_wrist", "wr": "cam_right_wrist"}  # npz key -> HDF5 vision group; feats/<encoder>[_<key>]
QPOS = ("left_arm_joint_states", "left_ee_joint_states", "right_arm_joint_states", "right_ee_joint_states")
VAL_FROM = 45  # 50 demos per task: demos 45-49 are val (the RoboTwin recipe trains with --trainval)


def _ent(x):  # RoboTwin Actor wrapper -> sapien Entity
    return getattr(x, "actor", x)


# ---------------- RoboTwin environment helpers ----------------

def to256(img, n=256):  # (h,w,3) uint8 -> n x n; use the same function on the observations at inference
    import cv2
    return cv2.resize(np.ascontiguousarray(img), (n, n), interpolation=cv2.INTER_AREA)


def jpeg(x):  # JPEG round trip of the collected frames (cv2 default quality 95, encoded as BGR)
    import cv2
    return cv2.cvtColor(cv2.imdecode(cv2.imencode(".jpg", cv2.cvtColor(x, cv2.COLOR_RGB2BGR))[1], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def src_dir(cfg, task):  # RoboTwin collection output <RT>/data/<cfg>/<task>/aloha_agilex
    return os.path.join(RT, "data", cfg, task, EMB)


def rt_path():  # RoboTwin uses relative paths (./assets, ./env_cfg): chdir into the source tree; applies $RT_DENOISER
    os.chdir(RT)
    for p in (RT, os.path.join(RT, "description/utils")):
        if p not in sys.path:
            sys.path.insert(0, p)
    d = os.environ.get("RT_DENOISER", "")
    if d:  # RoboTwin calls sapien.core.render.set_ray_tracing_denoiser("oidn") when it builds a scene: redirect it to $RT_DENOISER
        import sapien.core as sc
        f = sc.render.set_ray_tracing_denoiser
        if not hasattr(f, "rt_denoiser"):
            sc.render.set_ray_tracing_denoiser = g = lambda _name: f(d)
            g.rt_denoiser = d


class _Slot:
    """Machine-wide semaphore (n file locks of one kind, released automatically when a process exits, crashes or is killed).
    Creating / destroying many Vulkan render contexts at once can stall the GPU driver, so scene construction is queued
    ($SWIFTWAM_MAX_BUILD at a time, default 4) and at most $RT_MAX_ENVS (default 24) RoboTwin render processes run on a
    machine. Lock directory $SWIFTWAM_LOCKS (default <temp dir>/swiftwam_locks), shared by all jobs on the machine."""
    DIR = os.environ.get("SWIFTWAM_LOCKS", os.path.join(tempfile.gettempdir(), "swiftwam_locks"))

    def __init__(s, kind, n, check=None):  # check: called while waiting (e.g. raise SystemExit when the parent is gone)
        s.kind, s.n, s.check, s.f = kind, n, check, None

    def acquire(s):
        os.makedirs(s.DIR, exist_ok=True)
        while True:
            for i in random.sample(range(s.n), s.n):
                f = open(os.path.join(s.DIR, f"{s.kind}_{i}"), "a")
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    f.close()
                    continue
                os.ftruncate(f.fileno(), 0)  # holder info
                f.write(f"{os.getpid()} {time.time():.0f}\n")
                f.flush()
                s.f = f
                return s
            if s.check is not None:
                s.check()
            time.sleep(0.2 + 0.5 * random.random())

    def release(s):
        if s.f is not None:
            try:
                os.ftruncate(s.f.fileno(), 0)
            except OSError:
                pass
            s.f.close()
            s.f = None


def _slot_call(fn, **kw):  # call fn inside a machine-wide "build" slot; the slot is released after $RT_SLOT_MAX s (default 120) at the latest
    import threading
    sl = _Slot("build", int(os.environ.get("SWIFTWAM_MAX_BUILD", 4))).acquire()
    t = threading.Timer(float(os.environ.get("RT_SLOT_MAX", 120)), sl.release)
    t.daemon = True
    t.start()
    try:
        return fn(**kw)
    finally:
        t.cancel()
        sl.release()


def _setup(env, **kw):  # scene / render-context creation, queued machine-wide
    return _slot_call(env.setup_demo, **kw)


def _close(env, **kw):
    return _slot_call(env.close_env, **kw)


def rt_hold():  # machine-wide cap on RoboTwin render processes; waits when full, exits when the parent is gone
    def check():
        if os.getppid() == 1:
            raise SystemExit
    return _Slot("robotwin", int(os.environ.get("RT_MAX_ENVS", 24)), check).acquire()


def task_args(task, cfg):
    """Task arguments as RoboTwin's collect_data.main (call rt_path() first)."""
    import yaml
    from envs import CONFIGS_PATH
    with open(os.path.join(CONFIGS_PATH, f"{cfg}.yml"), encoding="utf-8") as f:
        a = yaml.safe_load(f)
    with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"), encoding="utf-8") as f:
        emb = yaml.safe_load(f)
    with open(os.path.join(CONFIGS_PATH, "_camera_config.yml"), encoding="utf-8") as f:
        cam = yaml.safe_load(f)
    e = a["embodiment"]
    assert len(e) == 1, "single embodiment (aloha_agilex) only"
    rf = emb[e[0]]["file_path"]
    with open(os.path.join(rf, "config.yml"), encoding="utf-8") as f:
        ec = yaml.safe_load(f)
    a.update(task_name=task, task_config=cfg, left_robot_file=rf, right_robot_file=rf, dual_arm_embodied=True, left_embodiment_config=ec,
             right_embodiment_config=ec, embodiment_name=str(e[0]), head_camera_h=cam[a["camera"]["head_camera_type"]]["h"],
             head_camera_w=cam[a["camera"]["head_camera_type"]]["w"], save_path=src_dir(cfg, task))
    return a


# ---------------- worker processes with a timeout (SAPIEN occasionally hangs under GPU contention) ----------------

_ENV = {}


def _env(task, cfg):  # per worker: environment object and arguments cached by (task, config)
    if (task, cfg) not in _ENV:
        from scripts.collect_data import class_decorator
        _ENV[(task, cfg)] = (class_decorator(task), task_args(task, cfg))
    return _ENV[(task, cfg)]


def _wmain(conn):
    rt_path()
    keep = rt_hold()  # noqa: F841 (held until the process exits)
    while True:
        m = conn.recv()
        if m is None:
            break
        fn, arg = m
        try:
            conn.send(("ok", globals()[fn](*arg)))
        except Exception as e:
            conn.send(("err", f"{type(e).__name__}: {e}"))


class Workers:
    """n persistent (spawned) workers: submit(key, function name, args) -> poll() gives [(key, "ok" | "err" | "timeout" | "dead", result)].
    A call running longer than `timeout` seconds kills its process and starts a fresh one (reported as timeout; the caller retries
    or counts a failure). gpus: GPUs assigned round-robin to the workers. Functions are looked up by name in this module's globals."""

    def __init__(s, n, timeout, gpus=None, recycle=0):  # recycle: replace a worker after this many calls (SAPIEN memory grows)
        s.ctx, s.timeout, s.gpus, s.ws, s.recycle = mp.get_context("spawn"), timeout, gpus or [], [None] * n, recycle
        for i in range(n):
            s._start(i)

    def _start(s, i):
        env0 = os.environ.get("CUDA_VISIBLE_DEVICES")
        if s.gpus:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(s.gpus[i % len(s.gpus)])
        a, b = s.ctx.Pipe()
        pr = s.ctx.Process(target=_wmain, args=(b,), daemon=True)
        pr.start()
        if s.gpus:
            os.environ.pop("CUDA_VISIBLE_DEVICES") if env0 is None else os.environ.__setitem__("CUDA_VISIBLE_DEVICES", env0)
        s.ws[i] = [pr, a, None, 0.0, 0]  # process, pipe, current key, start time, completed calls

    def free(s):
        return sum(w[2] is None for w in s.ws)

    def busy(s):
        return len(s.ws) - s.free()

    def submit(s, key, fn, arg):
        i = next(i for i, w in enumerate(s.ws) if w[2] is None)
        s.ws[i][1].send((fn, arg))
        s.ws[i][2], s.ws[i][3] = key, time.time()

    def poll(s, wait=2.0):
        from multiprocessing.connection import wait as mwait
        live = [w[1] for w in s.ws if w[2] is not None]
        if live:
            mwait(live, wait)
        out = []
        for i, w in enumerate(s.ws):
            if w[2] is None:
                continue
            if w[1].poll():
                try:
                    st, r = w[1].recv()
                except (EOFError, OSError):  # worker crashed (e.g. OOM): reported as dead, replaced
                    st, r = "dead", None
                out.append((w[2], st, r))
                w[2] = None
                w[4] += 1
                if st in ("dead", "err") or (s.recycle and w[4] >= s.recycle):  # a worker that raised may be in a bad state
                    try:
                        w[1].send(None)
                        w[0].join(30)
                    except Exception:
                        pass
                    if w[0].is_alive():
                        w[0].kill()
                        w[0].join(5)
                    s._start(i)
            elif time.time() - w[3] > s.timeout:
                out.append((w[2], "timeout", None))
                w[0].kill()
                w[0].join(5)
                s._start(i)
        return out

    def close(s):
        for w in s.ws:
            try:
                w[1].send(None)
            except Exception:
                pass
        for w in s.ws:
            w[0].join(10)
            if w[0].is_alive():
                w[0].kill()


# ---------------- parallel version of the official collection (both stages of collect_data.py; the first n_ep successes in seed order) ----------------

def _cseed(task, cfg, seed):  # stage 1 (seed search of collect_data.run): expert plan + success check + joint limits -> _traj_data/episodeseed<seed>.pkl
    env, a = _env(task, cfg)
    try:
        _setup(env, now_ep_num=0, seed=seed, **dict(a, need_plan=True))
        env.play_once()
        ok = bool(env.plan_success and env.check_success())
        if ok:
            ok = bool(env.planned_joints_legal()[0])
            if ok:
                env.save_traj_data(f"seed{seed}")
        _close(env)
        return ok
    except Exception:
        try:
            _close(env)
        except Exception:
            pass
        return False


def _creplay(task, cfg, k, seed):  # stage 2 (collection of collect_data.run): replay the joint path, render, write instruction/ and HDF5
    from scripts.collect_data import build_episode_instructions
    env, a = _env(task, cfg)
    a = dict(a, need_plan=False, render_freq=0, save_data=True)
    _setup(env, now_ep_num=k, seed=seed, **a)
    tr = env.load_tran_data(k)
    env.set_path_lst(dict(a, left_joint_path=tr["left_joint_path"], right_joint_path=tr["right_joint_path"]))
    info = env.play_once()
    ed = build_episode_instructions(a, info, k, seed)
    _close(env, clear_cache=(k + 1) % a["clear_cache_freq"] == 0)
    env.merge_pkl_to_hdf5_video(instructions=ed["seen"])
    env.remove_data_cache()
    return info, bool(env.check_success())


def collect(task, cfg, n_ep, W, t0):
    """Parallel collect_data.sh: continues an existing seed.txt (all seeds before its maximum were tried) and dispatches seeds in
    ascending order with at most (still missing) in flight, so the result is "the first n_ep successful seeds from 0" as in the
    serial collector (a timed-out seed counts as a failure); then replays the missing episodes in parallel (2 retries on timeout).
    Output files have the same format as the official collector."""
    d = src_dir(cfg, task)
    os.makedirs(os.path.join(d, "_traj_data"), exist_ok=True)
    sp = os.path.join(d, "seed.txt")
    seeds = [int(x) for x in open(sp).read().split()] if os.path.exists(sp) else []
    nxt, ok = (max(seeds) + 1 if seeds else 0), {}
    while len(seeds) + sum(ok.values()) < n_ep or W.busy():
        while len(seeds) + sum(ok.values()) + W.busy() < n_ep and W.free():
            W.submit(nxt, "_cseed", (task, cfg, nxt))
            nxt += 1
        for s_, st, r in W.poll():
            ok[s_] = st == "ok" and bool(r)
            print(f"{task} seed {s_} {'ok' if ok[s_] else 'failed' if st == 'ok' else st} ({len(seeds) + sum(ok.values())} / {n_ep}, "
                  f"{time.time() - t0:.0f}s)", flush=True)
    for s_ in sorted(x for x, v in ok.items() if v)[:n_ep - len(seeds)]:  # episode numbers in seed order (as the serial collector)
        os.replace(os.path.join(d, "_traj_data", f"episodeseed{s_}.pkl"), os.path.join(d, "_traj_data", f"episode{len(seeds)}.pkl"))
        seeds.append(s_)
    with open(sp, "w") as f:
        f.write("".join(f"{x} " for x in seeds))
    todo = [k for k in range(n_ep) if not os.path.exists(os.path.join(d, "data", f"episode_{k:07d}.hdf5"))]
    tries, ip = {}, os.path.join(d, "scene_info.json")
    info = json.load(open(ip)) if os.path.exists(ip) else {}
    while todo or W.busy():
        while todo and W.free():
            k = todo.pop(0)
            shutil.rmtree(os.path.join(d, ".cache", f"episode{k}"), ignore_errors=True)
            W.submit(k, "_creplay", (task, cfg, k, seeds[k]))
        for k, st, r in W.poll():
            if st == "ok":
                info[f"episode_{k}"] = r[0]
                with open(ip, "w") as f:
                    json.dump(info, f, ensure_ascii=False, indent=4)
            elif tries.get(k, 0) < 2:
                tries[k] = tries.get(k, 0) + 1
                todo.append(k)
            print(f"{task} episode {k} replay {('ok' if r[1] else 'failed') if st == 'ok' else st} ({time.time() - t0:.0f}s)", flush=True)
    for f in glob.glob(os.path.join(d, "_traj_data", "episodeseed*.pkl")):
        os.remove(f)
    return task, len(seeds), sum(os.path.exists(os.path.join(d, "data", f"episode_{k:07d}.hdf5")) for k in range(n_ep)), time.time() - t0


def fast_path(out, task, d, keys):  # DR npz written by swiftwam.datagen.rt_dr3: <out>/<task>/demo_<d>[_<key group>].npz
    return os.path.join(out, task, f"demo_{d}{'' if keys == ('rgb',) else '_' + '+'.join(keys)}.npz")


# ---------------- data root ----------------

def read_frames(p, key="rgb", stride=2, img=256):
    """Frames of one demo -> (ceil(T/stride), img, img, 3) uint8 through to256 (also used at inference).
    p: a clean HDF5 of the official collector (vision/cam_*/colors, decoded with RoboTwin's data/decode_image_bit), or a DR npz
    ("...npz#n" = only the first n frames, cut to the clean length; already strided and img^2; wrists live in demo_<d>_wl+wr.npz)."""
    import h5py
    if ".npz" in p:
        p, n = (p.split("#") + [""])[:2]
        q = p if key == "rgb" else p[:-4] + "_wl+wr.npz"
        with np.load(q) as z:
            return z[key][:int(n)] if n else z[key]
    with h5py.File(p, "r") as f:
        assert "vision" in f, f"{p}: not an HDF5 of the RoboTwin collector (vision/cam_*/colors)"
        if RT not in sys.path:
            sys.path.insert(0, RT)
        from data.decode_image_bit import decode_image_bit
        b = f["vision"][CAMS[key]]["colors"]
        return np.stack([to256(decode_image_bit(b[i]), img) for i in range(0, len(b), stride)])


def _xpl_demo(p):  # small arrays of a collector HDF5: qpos (T,14), action (T,14) (= next qpos)
    import h5py
    with h5py.File(p, "r") as f:
        q = np.concatenate([f["state"][x][()] for x in QPOS], 1).astype(np.float32)
        a = np.concatenate([f["action"][x][()] for x in QPOS], 1).astype(np.float32)
        nimg = len(f["vision/cam_head/colors"])
    assert nimg == len(q) and q.shape[1] == 14, (p, q.shape, nimg)
    return q, a


def _root_task(job):  # all sources of one task: small arrays + instructions (no images)
    task, srcs, stride, variants = job
    out = []
    for src, d in srcs:
        if src == "dr":  # 3D-DR re-renders: d = "<RoboTwin data dir (instructions of demo_clean)>|<DR npz root>"
            rt, fd = d.split("|")
            for v in variants:
                for k in range(50):
                    np_ = fast_path(fd, task, 1000 * v + k, ("rgb",))
                    if not os.path.exists(np_):
                        continue
                    with np.load(np_) as z:
                        m, qq = json.loads(str(z["meta"])), z["qpos"]
                    if not m["ok"]:
                        continue
                    nc = next((len(e["a_full"]) for e in out if e["src"] != "dr" and e["k"] == k), None)  # clean frame count
                    if nc is not None and len(qq) == nc + 1:  # the DR replay records one extra saving point after the last waypoint: cut
                        qq = qq[:nc]
                    q, a = qq, np.concatenate([qq[1:], qq[-1:]])
                    p = f"{np_}#{len(np.arange(0, len(qq), stride))}"
                    ins = json.load(open(os.path.join(rt, "demo_clean", task, EMB, "instruction", f"episode_{k:07d}.json")))
                    idx = np.arange(0, len(q), stride)
                    out.append(dict(task=task, src=src, k=k, demo=1000 * v + k, path=p, q=q[idx], a=a[idx], a_full=a, seen=ins["seen"],
                                    split=int(k >= VAL_FROM)))
            continue
        assert src == "clean", src  # clean collection (collector HDF5: <d>/<task>/aloha_agilex/data/episode_XXXXXXX.hdf5)
        n = len(glob.glob(os.path.join(d, task, EMB, "data", "episode*.hdf5")))
        for k in range(n):
            p = os.path.join(d, task, EMB, "data", f"episode_{k:07d}.hdf5")
            q, a = _xpl_demo(p)
            ins = json.load(open(os.path.join(d, task, EMB, "instruction", f"episode_{k:07d}.json")))
            idx = np.arange(0, len(q), stride)
            out.append(dict(task=task, src=src, k=k, demo=k, path=p,
                            q=q[idx], a=a[idx], a_full=a, seen=ins["seen"], split=int(k >= VAL_FROM)))
    return task, out


def root(out, srcs, tasks, stride=2, img=256, P=4, workers=32, variants=(1, 2, 3)):
    """Collector HDF5 (+ DR npz) -> <out>/{meta/(index.npz, tasks.json, actions.npy, states/qpos.npy, langs_aug.json,
    src_h5.json), h5/robotwin/<task>_demo.hdf5}. srcs: [("clean", clean root), ("dr", "<RoboTwin data dir>|<DR npz root>")].
    Frame order: task name -> source (clean first) -> k (DR: variant -> k).
    split: k >= 45 is val. Instruction table: one row per demo = its own first P seen instructions (encode.py --per_demo_aug)."""
    import h5py
    mdir, sdir, hdir = os.path.join(out, "meta"), os.path.join(out, "meta", "states"), os.path.join(out, "h5", SUITE)
    for x in (mdir, sdir, hdir):
        os.makedirs(x, exist_ok=True)
    with mp.get_context("spawn").Pool(min(workers, len(tasks))) as pool:
        res = dict(pool.imap_unordered(_root_task, [(t, srcs, stride, tuple(variants)) for t in tasks]))
    tasks = sorted(tasks)
    bad = 0
    for t in tasks:  # a DR version must have the frame count of the clean demo with the same k (frame-aligned pairs)
        cl = {e["k"]: len(e["q"]) for e in res[t] if e["src"] != "dr"}
        keep = [e for e in res[t] if e["src"] != "dr" or cl.get(e["k"]) == len(e["q"])]
        bad += len(res[t]) - len(keep)
        res[t] = keep
    if bad:
        print(f"dropped {bad} DR demos whose frame count differs from the clean demo", flush=True)
    demos = [e for t in tasks for e in res[t]]
    ln = np.array([len(e["q"]) for e in demos], np.int64)
    st = np.concatenate([[0], np.cumsum(ln)[:-1]]).astype(np.int64)
    tj = [{"suite": SUITE, "task": t, "language": res[t][0]["seen"][0]} for t in tasks]
    tid = np.array([tasks.index(e["task"]) for e in demos], np.int32)
    np.savez(os.path.join(mdir, "index.npz"), demo_start=st, demo_len=ln, task_id=tid, demo=np.array([e["demo"] for e in demos], np.int32),
             split=np.array([e["split"] for e in demos], np.int8))
    json.dump(tj, open(os.path.join(mdir, "tasks.json"), "w"), ensure_ascii=False, indent=1)
    np.save(os.path.join(mdir, "actions.npy"), np.concatenate([e["a"] for e in demos]))
    np.save(os.path.join(sdir, "qpos.npy"), np.concatenate([e["q"] for e in demos]))
    json.dump({"rows": [e["seen"][:P] for e in demos], "demo_row": list(range(len(demos)))}, open(os.path.join(mdir, "langs_aug.json"), "w"),
              ensure_ascii=False)
    json.dump({"paths": [e["path"] for e in demos], "stride": stride, "img": img}, open(os.path.join(mdir, "src_h5.json"), "w"))
    for t in tasks:  # all 16.7 Hz waypoints for the IDM (idm.load_actions)
        with h5py.File(os.path.join(hdir, f"{t}_demo.hdf5"), "w") as h:
            for e in res[t]:
                h[f"data/demo_{e['demo']}/actions"] = e["a_full"]
    print(f"root -> {out}: {len(tasks)} tasks, {len(demos)} demos ({dict((s_, sum(e['src'] == s_ for e in demos)) for s_, _ in srcs)}), "
          f"{int(ln.sum())} frames", flush=True)


def clean(src, out, encoder="dinov2_vits14", views="wl,wr", name="hwf", text="flan-t5-large_seen64"):
    """Clean-only view of a root (demo id < 1000): meta/index.npz restricted to those rows (original order; demo_start stays the
    global frame index), symlinks to the other meta files, h5/ and feats.npy (no copy, no "parts": Feats reads the rows through
    demo_start), the multi-view info <encoder><name> and the per-demo instruction table restricted to the rows. Running it again
    with another encoder only adds that encoder's stores."""
    import torch
    S, O = os.path.realpath(src), out
    ix = dict(np.load(os.path.join(S, "meta/index.npz")))
    dm = ix["demo"]
    c = np.flatnonzero(dm < 1000)
    if os.path.exists(os.path.join(O, "meta/index.npz")):
        oi = np.load(os.path.join(O, "meta/index.npz"))
        assert all(np.array_equal(oi[k], v[c]) for k, v in ix.items()), f"{O} is not the clean view of {S}"
    else:
        assert not os.path.lexists(os.path.join(O, "meta")), O
        os.makedirs(os.path.join(O, "meta"))
        np.savez(os.path.join(O, "meta/index.npz"), **{k: v[c] for k, v in ix.items()})
        for f in sorted(os.listdir(os.path.join(S, "meta"))):
            if f != "index.npz":
                os.symlink(os.path.join(S, "meta", f), os.path.join(O, "meta", f))
        os.symlink(os.path.join(S, "h5"), os.path.join(O, "h5"))
        t = torch.load(os.path.join(S, f"text/{text}.pt"), map_location="cpu")
        assert set(t) == {"emb", "mask", "demo_row"} and len(t["demo_row"]) == len(dm), set(t)
        rows = t["demo_row"][torch.from_numpy(c)].long()
        os.makedirs(os.path.join(O, "text"))
        torch.save({"emb": t["emb"][rows].clone(), "mask": t["mask"][rows].clone(), "demo_row": torch.arange(len(c), dtype=t["demo_row"].dtype)},
                   os.path.join(O, f"text/{text}.pt"))
    vs = [encoder] + [f"{encoder}_{v}" for v in views.split(",") if v]
    for v in vs:
        os.makedirs(os.path.join(O, "feats", v), exist_ok=True)
        if not os.path.lexists(os.path.join(O, f"feats/{v}/feats.npy")):
            os.symlink(os.path.join(S, f"feats/{v}/feats.npy"), os.path.join(O, f"feats/{v}/feats.npy"))
        inf = {k: x for k, x in json.load(open(os.path.join(S, f"feats/{v}/info.json"))).items() if k not in ("parts", "base")}
        assert "views" not in inf, (v, inf)
        json.dump(inf, open(os.path.join(O, f"feats/{v}/info.json"), "w"))
    i = json.load(open(os.path.join(S, f"feats/{encoder}/info.json")))
    h = {k: i[k] for k in ("encoder", "layers", "grid", "dim", "img") if k in i}
    h.update(base=i.get("base", i["encoder"]), views=vs)
    os.makedirs(os.path.join(O, f"feats/{encoder}{name}"), exist_ok=True)
    json.dump(h, open(os.path.join(O, f"feats/{encoder}{name}/info.json"), "w"))
    print(f"clean view {O}: {len(c)} demos, {int(ix['demo_len'][c].sum())} frames ({encoder})", flush=True)


def main():
    p = argparse.ArgumentParser(description="RoboTwin 2.0: parallel collection, data-root building and the clean-only view.")
    p.add_argument("cmd", choices=["collect", "root", "clean"])
    p.add_argument("--clean_root", default="", help="root: the clean collection (<root>/<task>/aloha_agilex/data/episode_XXXXXXX.hdf5)")
    p.add_argument("--dr_root", default="", help="root: add the 3D-DR npz: '<RoboTwin data dir>|<DR npz root>' (instructions come from <data dir>/demo_clean)")
    p.add_argument("--dr_variants", default="1,2,3", help="root: DR variants to include (demo id = 1000 * v + k)")
    p.add_argument("--P", type=int, default=4, help="root: per-demo instruction table keeps the first P seen instructions")
    p.add_argument("--out", default="", help="root / clean: output data root")
    p.add_argument("--src", default="", help="clean: source root")
    p.add_argument("--encoder", default="dinov2_vits14", help="clean: feature stores feats/<encoder>[_<view>] to link")
    p.add_argument("--views", default="wl,wr", help="clean: extra camera stores (comma-separated)")
    p.add_argument("--name", default="hwf", help="clean: multi-view directory suffix feats/<encoder><name>")
    p.add_argument("--tasks", nargs="+", default=["all"], help="task names, or 'all' (root: every task directory of --clean_root; "
                                                               "collect: the 50 tasks in swiftwam/datagen/lists/robotwin_tasks.txt)")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--gpus", default="", help="collect: comma-separated GPUs used round-robin by the workers (empty = inherit)")
    a = p.parse_args()
    if a.cmd == "clean":
        assert a.src and a.out, "clean needs --src and --out"
        return clean(a.src, a.out, a.encoder, a.views, a.name)
    if a.cmd == "root":
        assert a.out and a.clean_root, "root needs --out and --clean_root"
        srcs = [("clean", os.path.abspath(a.clean_root))] + ([("dr", a.dr_root)] if a.dr_root else [])
        r0 = srcs[0][1]
        tasks = sorted(x for x in os.listdir(r0) if os.path.isdir(os.path.join(r0, x))) if a.tasks == ["all"] else a.tasks
        return root(os.path.abspath(a.out), srcs, tasks, P=a.P, workers=a.workers, variants=[int(v) for v in a.dr_variants.split(",")])
    lst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datagen", "lists", "robotwin_tasks.txt")  # the 50 official tasks
    tasks = open(lst).read().split() if a.tasks == ["all"] else a.tasks
    rt_path()
    W, t0 = Workers(a.workers, 3600, [g for g in a.gpus.split(",") if g]), time.time()  # a call running > 1 h restarts its worker
    try:
        for t in tasks:
            print(collect(t, "demo_clean", 50, W, t0), flush=True)
    finally:
        W.close()


if __name__ == "__main__":
    main()
