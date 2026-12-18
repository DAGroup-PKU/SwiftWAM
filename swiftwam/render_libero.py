"""Re-render LIBERO demonstrations from the simulator states stored in the official *_demo.hdf5 (256x256), export the
low-dimensional observations and per-frame success, and build <root>/meta/.

  python -m swiftwam.render_libero --libero-root <datasets> --out <dir> [--suites libero_goal ...]
  python -m swiftwam.render_libero --build-meta --out <dir> [--suites ...]

Alignment: states[t] in the hdf5 is the state before actions[t] (robosuite DataCollectionWrapper convention), so frame t =
render of states[t] and actions[t] = the 20 Hz action executed on that frame; every 2nd step is rendered (10 Hz) and the actions
in between are dropped from meta/actions.npy (the IDM reads all 20 Hz actions from the hdf5). The dataset's own obs/agentview_rgb[t] is the
image after actions[t], one step later than here.
"""
import os

for _k, _v in [("MUJOCO_GL", "egl"), ("PYOPENGL_PLATFORM", "egl"), ("OMP_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1"),
               ("HDF5_USE_FILE_LOCKING", "FALSE")]:
    os.environ.setdefault(_k, _v)  # before importing mujoco / LIBERO

import argparse
import glob
import json
import multiprocessing as mp
import re
import resource
import time
import xml.etree.ElementTree as ET

import numpy as np

SUITES = ["libero_goal", "libero_spatial", "libero_object", "libero_10"]
VAL_FROM = 45


def upright(img):
    # robosuite's default IMAGE_CONVENTION is "opengl" (rows bottom-up): flipping vertically gives the upright image
    # (LIBERO's own VideoWriter also uses [::-1]).
    return img[::-1]


# ---------------- rendering ----------------

def list_jobs(a):
    from libero.libero import benchmark, get_libero_path
    root, bddl_root = a.libero_root or get_libero_path("datasets"), get_libero_path("bddl_files")
    jobs = []
    for s in a.suites:
        for t in benchmark.get_benchmark_dict()[s]().tasks:
            h5 = os.path.join(root, t.problem_folder, f"{t.name}_demo.hdf5")
            if not os.path.exists(h5):
                print(f"missing {h5}, skipped")
                continue
            bddl = os.path.join(bddl_root, t.problem_folder, t.bddl_file)
            jobs.append((s, t.name, t.language, bddl, h5, a.out, a.compress))
    return jobs


def init_worker():
    # without an explicit GPU, spread the workers' EGL contexts over the GPUs
    n = len(glob.glob("/dev/nvidia[0-9]*"))
    if n and "MUJOCO_EGL_DEVICE_ID" not in os.environ and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(mp.current_process()._identity[0] % n)


def make_env(bddl):
    from libero.libero.envs import OffScreenRenderEnv
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256, camera_names=["agentview", "robot0_eye_in_hand"])
    env.seed(0)
    env.reset()
    return env


def set_fixtures(env, xml):
    # fixtures (cabinets, stoves, ...) have no free joint: their placement lives in model.body_pos, not in states (reset adds
    # +-1 cm jitter), so it is copied from the model_file saved at recording time
    bodies = {b.get("name"): b for b in ET.fromstring(xml).iter("body")}
    m, miss = env.sim.model, 0
    for fx in env.env.fixtures_dict.values():
        b = bodies.get(fx.root_body)
        if b is None:
            miss += 1
            continue
        i = m.body_name2id(fx.root_body)
        m.body_pos[i] = [float(x) for x in b.get("pos", "0 0 0").split()]
        m.body_quat[i] = [float(x) for x in b.get("quat", "1 0 0 0").split()]
    # robot base as recorded as well: in a few tasks (e.g. LIVING_ROOM_SCENE2_pick_up_the_butter_and_put_it_in_the_basket) the
    # current env's base (x -0.51) differs from the recorded model_file (-0.65)
    for rb in (r.robot_model.root_body for r in env.env.robots):
        b = bodies.get(rb)
        if b is not None:
            i = m.body_name2id(rb)
            m.body_pos[i] = [float(x) for x in b.get("pos", "0 0 0").split()]
            m.body_quat[i] = [float(x) for x in b.get("quat", "1 0 0 0").split()]
    return miss


def render_demo(env, g):
    states, actions = g["states"][()], g["actions"][()].astype(np.float32)
    assert states.shape[1] == env.get_sim_state().size, f"state dim {states.shape[1]} does not match the environment"
    if "model_file" not in g.attrs or set_fixtures(env, g.attrs["model_file"]):
        print("warning: model_file missing or incomplete, keeping the fixture placement of reset", flush=True)
    idx = np.arange(0, min(len(states), len(actions)), 2)
    cols, succ = {}, []
    for t in idx:
        obs = env.regenerate_obs_from_state(states[t])  # set_state -> forward -> refresh observables
        succ.append(bool(env.check_success()))
        for k, v in obs.items():
            cols.setdefault(k, []).append(v)
    d = {"rgb": np.stack([upright(x) for x in cols["agentview_image"]]), "wrist": np.stack([upright(x) for x in cols["robot0_eye_in_hand_image"]]),
         "actions": actions[idx], "success": np.array(succ, bool)}
    for k, v in cols.items():
        # keys ending in "-state" are robosuite's per-modality concatenations (task-dependent size): not stored
        if np.ndim(v[0]) <= 1 and not k.endswith("-state"):
            d["s__" + k] = np.asarray(v, np.float32).reshape(len(idx), -1)
    return d


def save_npz(path, d, compress=False):
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        (np.savez_compressed if compress else np.savez)(fh, **d)
    os.replace(tmp, path)


def render_task(job):
    import h5py
    suite, task, lang, bddl, h5, out, compress = job
    odir = os.path.join(out, "render", suite, task)
    os.makedirs(odir, exist_ok=True)
    n = frames = 0
    try:
        with h5py.File(h5, "r") as f:
            names = sorted((k for k in f["data"].keys() if k.startswith("demo_")), key=lambda s: int(s[5:]))
            todo = [(int(k[5:]), k) for k in names]
            todo = [(i, k) for i, k in todo if not os.path.exists(os.path.join(odir, f"demo_{i:03d}.npz"))]
            if not todo:
                return suite, task, 0, 0, ""
            env = make_env(bddl)
            for i, k in todo:
                d = render_demo(env, f["data"][k])
                d["meta"] = np.array(json.dumps({"suite": suite, "task": task, "language": lang, "demo": i, "stride": 2}))
                save_npz(os.path.join(odir, f"demo_{i:03d}.npz"), d, compress)
                n, frames = n + 1, frames + len(d["success"])
            env.close()
    except Exception as e:
        return suite, task, n, frames, repr(e)
    return suite, task, n, frames, ""


def render_all(a):
    jobs = list_jobs(a)
    if not jobs:
        return print("nothing to render")
    t0 = time.time()
    # one task per worker process (no EGL / MuJoCo resources accumulate)
    with mp.Pool(min(a.workers, len(jobs)), initializer=init_worker, maxtasksperchild=1) as pool:
        for j, (s, t, n, fr, err) in enumerate(pool.imap_unordered(render_task, jobs), 1):
            msg = f"[{j}/{len(jobs)}] {s}/{t}: rendered {n} demos, {fr} frames, {time.time() - t0:.0f}s"
            print(msg + (f"  error: {err}" if err else ""), flush=True)


# ---------------- meta ----------------

def build_meta(out, suites):
    # global frame order: suites in the order given -> task name -> demo number
    tasks, demos = [], []
    for s in suites:
        sdir = os.path.join(out, "render", s)
        for t in sorted(os.listdir(sdir)) if os.path.isdir(sdir) else []:
            fs = sorted((int(m[1]), os.path.join(sdir, t, n)) for n in os.listdir(os.path.join(sdir, t))
                        if (m := re.fullmatch(r"demo_(\d+)\.npz", n)))
            if fs:
                with np.load(fs[0][1]) as z:
                    tasks.append({"suite": s, "task": t, "language": json.loads(str(z["meta"]))["language"]})
                demos += [(len(tasks) - 1, k, p) for k, p in fs]
    if not demos:
        return print(f"no demos under {out}/render")

    # pass 1: small arrays only -> length of every demo and size of every state key
    lens, dims, strides, metas = [], {}, set(), []
    for _, _, p in demos:
        with np.load(p) as z:
            lens.append(len(z["success"]))
            metas.append(json.loads(str(z["meta"])))
            strides.add(metas[-1]["stride"])
            for k in z.files:
                if k.startswith("s__"):
                    dims[k[3:]] = max(dims.get(k[3:], 0), z[k].shape[1])
    if len(strides) > 1:
        print(f"warning: mixed strides {sorted(strides)}")
    N, lens = int(sum(lens)), np.array(lens, np.int64)
    start = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)

    mdir, sdir = os.path.join(out, "meta"), os.path.join(out, "meta", "states")
    os.makedirs(sdir, exist_ok=True)
    for f in glob.glob(os.path.join(sdir, "*.npy")):  # remove stale keys
        os.remove(f)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)  # one fd per memmap
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, min(hard, 65536)), hard))
    except (ValueError, OSError):
        pass
    mm = {k: np.lib.format.open_memmap(os.path.join(sdir, f"{k}.npy"), "w+", np.float32, (N, d)) for k, d in dims.items()}
    for m in mm.values():
        m[:] = np.nan
    with np.load(demos[0][2]) as z:
        ad = z["actions"].shape[1]  # action size: LIBERO 7
    acts = np.zeros((N, ad), np.float32)

    # pass 2: write every demo into the preallocated arrays
    for (_, _, p), s, n in zip(demos, start, lens):
        with np.load(p) as z:
            acts[s:s + n] = z["actions"]
            for k in z.files:
                if k.startswith("s__"):
                    a = z[k]
                    mm[k[3:]][s:s + n, :a.shape[1]] = a
    for m in mm.values():
        m.flush()

    tid, dno = np.array([d[0] for d in demos], np.int32), np.array([d[1] for d in demos], np.int32)
    split = (dno >= VAL_FROM).astype(np.int8)  # demo number >= VAL_FROM is val
    np.save(os.path.join(mdir, "actions.npy"), acts)
    np.savez(os.path.join(mdir, "index.npz"), demo_start=start, demo_len=lens, task_id=tid, demo=dno, split=split)
    with open(os.path.join(mdir, "tasks.json"), "w") as f:
        json.dump(tasks, f, ensure_ascii=False, indent=1)
    print(f"meta: {len(tasks)} tasks, {len(demos)} demos, {N} frames, {len(dims)} state keys -> {mdir}")


def main():
    p = argparse.ArgumentParser(description="LIBERO: re-render from simulator states + build meta.")
    p.add_argument("--libero-root", default=None, help="<root>/<suite>/<task>_demo.hdf5; default get_libero_path('datasets')")
    p.add_argument("--out", required=True)
    p.add_argument("--suites", nargs="+", default=SUITES, choices=SUITES, help="also the task order of --build-meta")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--compress", action="store_true", help="compressed npz (smaller, slower)")
    p.add_argument("--build-meta", action="store_true", help="no rendering: scan <out>/render and build <out>/meta")
    a = p.parse_args()
    build_meta(a.out, a.suites) if a.build_meta else render_all(a)


if __name__ == "__main__":
    main()
