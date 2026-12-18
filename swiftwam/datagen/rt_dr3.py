"""RoboTwin 3D re-rendering: re-render every clean demonstration under 3D appearance randomisation. The same seed and the same recorded
joint path are replayed (object layout and physics unchanged); only appearance changes:
- distractors: 6-12 objects from YCB (ai-habitat/ycb) and Google Scanned Objects (codepawl/scanned-objects-glb), original
  scale, random yaw, render-only (no collision). They avoid the task's prohibited areas and this demo's swept volume: a
  non-rendering physics replay records every arm link and task-object position; no arm-link point may lie within the
  distractor footprint + 6 cm and below its top + 8 cm, no task-object point within the footprint + 6 cm (at any height).
- textures (table and wall independently): 45 pct DTD photos, 45 pct low-saturation 1/f procedural textures (noise / wood /
  granite / fabric / tile / marble), 10 pct low-saturation flat colour.
- lights: directional and point light colours (30 pct near-monochrome) and intensities, ambient light.
- the three families appear independently with p = 0.9 (at least one); variants v = 1, 2, 3 (demo id 1000 * v + k);
  random numbers: numpy default_rng([100 + v, k, crc32(task)]) (never the global numpy RNG).
Output per (task, v, k): <out>/<task>/demo_<1000v+k>.npz with rgb (T',256,256,3) (stride 2, JPEG round trip as the collector,
then to256), qpos (T,14) at every saving point, meta (seed / ok / DR parameters / instructions). --keys wl,wr renders the two
wrist cameras of the same randomised scene into demo_<d>_wl+wr.npz.

  python -m swiftwam.datagen.rt_dr3 catalog --assets A           # asset catalog (size / up axis) -> A/catalog.json
  python -m swiftwam.datagen.rt_dr3 sweep  --assets A --sweep S --tasks all --workers 16
  python -m swiftwam.datagen.rt_dr3 drfast --assets A --sweep S --tasks all --variants 1,2,3 --out O --workers 24 --gpus 0,1
  python -m swiftwam.datagen.rt_dr3 drfast ... --keys wl,wr      # wrist views of the same scenes
Assets: A/ycb/meshes/<obj>/google_16k/textured.glb.orig, A/gso/engine/<obj>/<obj>.glb, A/dtd/**/*.jpg (DTD images).
Runs inside the RoboTwin environment ($ROBOTWIN_ROOT with the clean collection in data/demo_clean)."""
import argparse
import glob
import json
import os
import time
import zlib

import numpy as np

from .. import render_robotwin as RR

ASSETS = os.environ.get("SWIFTWAM_DR_ASSETS", "")
SWEEP = os.environ.get("SWIFTWAM_DR_SWEEP", "")
_C = {}


# ---------------- assets ----------------

UP = {"ycb": [1.0, 0.0, 0.0, 0.0], "gso": [0.7071068, 0.7071068, 0.0, 0.0]}  # mesh -> z-up rotation (wxyz): YCB is z-up; GSO glb is y-up (+90 deg about x)


def _qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def build_catalog():
    """YCB + GSO glb -> catalog.json: path, up rotation, footprint radius r, height h, local offset (footprint centre to the
    origin, bottom to z = 0). Only tabletop scale: largest horizontal extent 3-30 cm, height <= 30 cm."""
    import trimesh
    fs = []
    for f in sorted(glob.glob(f"{ASSETS}/ycb/meshes/*/google_16k/textured.glb.orig")):  # uncompressed textures (.orig), linked to a .glb name
        g = f[:-len("textured.glb.orig")] + "textured_orig.glb"
        if not os.path.lexists(g):
            os.symlink(os.path.basename(f), g)
        fs.append(("ycb", g))
    out, bad = [], 0
    fs += [("gso", f) for f in sorted(glob.glob(f"{ASSETS}/gso/engine/*/*.glb"))]  # engine/: plain geometry + JPEG textures (SAPIEN-readable)
    for src, f in fs:
        try:
            m = trimesh.load(f, force="mesh")
            up = UP[src]
            v = np.asarray(m.vertices) @ _qmat(up).T
            mn, mx = v.min(0), v.max(0)
            ex = mx - mn
            if not (0.03 <= max(ex[0], ex[1]) <= 0.30 and 0.01 <= ex[2] <= 0.30):
                continue
            c = (mn + mx) / 2
            out.append(dict(src=src, path=os.path.relpath(f, ASSETS), r=float(np.hypot(ex[0], ex[1]) / 2), h=float(ex[2]),
                            off=[float(-c[0]), float(-c[1]), float(-mn[2])], q=list(up)))
        except Exception:
            bad += 1
    json.dump(out, open(f"{ASSETS}/catalog.json", "w"))
    print(f"assets {len(out)} (YCB {sum(x['src'] == 'ycb' for x in out)}, GSO {sum(x['src'] == 'gso' for x in out)}), unreadable {bad}; "
          f"median footprint radius {np.median([x['r'] for x in out]):.3f} m, median height {np.median([x['h'] for x in out]):.3f} m")


def catalog():
    if "cat" not in _C:
        _C["cat"] = json.load(open(f"{ASSETS}/catalog.json"))
        _C["dtd"] = sorted(glob.glob(f"{ASSETS}/dtd/**/*.jpg", recursive=True))
    return _C["cat"], _C["dtd"]


# ---------------- low-saturation 1/f procedural textures ----------------

def _fnoise(r, n, beta):  # 1/f^beta spectrum noise normalised to [0, 1]
    f = np.fft.fftfreq(n)[:, None] ** 2 + np.fft.fftfreq(n)[None] ** 2
    f[0, 0] = 1
    z = np.fft.ifft2((r.standard_normal((n, n)) + 1j * r.standard_normal((n, n))) / f ** (beta / 2)).real
    return (z - z.min()) / (np.ptp(z) + 1e-9)


def _pal(r, k):  # low-saturation palette: HSV with S <= .35, V in .2-.9
    import colorsys
    h0 = r.random()
    return np.array([colorsys.hsv_to_rgb((h0 + r.normal(0, .05)) % 1, r.uniform(0, .35), r.uniform(.2, .9)) for _ in range(k)])


def nat_texture(r, n=512):
    y, x = np.mgrid[0:n, 0:n] / n
    kind = r.integers(6)
    if kind == 0:  # plain 1/f noise
        t = _fnoise(r, n, r.uniform(1.0, 2.2))
    elif kind == 1:  # wood: distorted rings + fine grain
        d = _fnoise(r, n, 2.0)
        t = 0.5 + 0.5 * np.sin(r.uniform(20, 80) * (y + r.uniform(0.05, 0.3) * d) + 2 * np.pi * r.random())
        t = 0.75 * t + 0.25 * _fnoise(r, n, 0.8)
    elif kind == 2:  # granite / terrazzo: multi-scale noise + speckles
        t = 0.6 * _fnoise(r, n, 1.2) + 0.4 * (r.random((n, n)) < r.uniform(0.02, 0.15))
    elif kind == 3:  # fabric: fine weave
        f = r.uniform(60, 160)
        t = 0.5 + 0.25 * np.sin(2 * np.pi * f * x) * np.sign(np.sin(2 * np.pi * f * y)) + 0.25 * _fnoise(r, n, 1.0)
    elif kind == 4:  # tiles: per-tile brightness + grout + fine noise
        m = int(r.integers(3, 12))
        gx, gy = np.floor(x * m), np.floor(y * m)
        tile = r.random((m + 1, m + 1))[gy.astype(int), gx.astype(int)]
        g = ((x * m) % 1 < 0.04) | ((y * m) % 1 < 0.04)
        t = np.where(g, 0.15, 0.4 + 0.3 * tile) + 0.15 * _fnoise(r, n, 1.0)
    else:  # marble: veins
        t = 0.5 + 0.5 * np.sin(r.uniform(4, 16) * (x + y) + r.uniform(2, 6) * _fnoise(r, n, 1.8))
        t = t ** r.uniform(1, 4)
    t = (t - t.min()) / (np.ptp(t) + 1e-9)
    pal = _pal(r, int(r.integers(2, 4)))
    k = t * (len(pal) - 1)
    lo = np.floor(k).astype(int).clip(0, len(pal) - 2)
    c = pal[lo] * (1 - (k - lo))[..., None] + pal[lo + 1] * (k - lo)[..., None]
    c = (c + r.uniform(0.0, 0.06) * r.standard_normal((n, n, 1))).clip(0, 1)
    return (c * 255).astype(np.uint8)


def _nat_png(seed):
    d = f"{ASSETS}/tex_cache"
    p = f"{d}/{seed}.png"
    if not os.path.exists(p):
        import imageio
        os.makedirs(d, exist_ok=True)
        imageio.imwrite(p + ".tmp.png", nat_texture(np.random.default_rng(seed)))
        os.replace(p + ".tmp.png", p)
    return p


# ---------------- swept volume (non-rendering physics replay) ----------------

def _lp(l):
    for g in ("entity_pose", "pose"):
        try:
            return np.asarray(getattr(l, g).p, np.float32)
        except Exception:
            pass
    return np.asarray(l.get_entity_pose().p, np.float32)


def _start(task, k):  # setup + replay path (as the clean collection's second stage)
    env, args = RR._env(task, "demo_clean")
    sdir = RR.src_dir("demo_clean", task)
    seed = [int(x) for x in open(os.path.join(sdir, "seed.txt")).read().split()][k]
    env.setup_demo(now_ep_num=k, seed=seed, **dict(args, need_plan=False, render_freq=0, save_data=True, save_path=sdir))
    tr = env.load_tran_data(k)
    env.set_path_lst(dict(need_plan=False, left_joint_path=tr["left_joint_path"], right_joint_path=tr["right_joint_path"]))
    return env, args, sdir, seed


def sweep(task, k):
    """<SWEEP>/<task>/<k>.npz: links (N,3) all arm links at every saving point; objs (M,3) task objects (and links of articulated
    task objects) at every saving point; ok."""
    p = f"{SWEEP}/{task}/{k}.npz"
    if os.path.exists(p):
        return p
    env, args, sdir, seed = _start(task, k)
    env.save_dir = os.path.join(SWEEP, ".scratch", task)
    links = env.robot.left_entity.get_links() + env.robot.right_entity.get_links()
    rob = {id(env.robot.left_entity), id(env.robot.right_entity)}
    arts = [l for a in env.scene.get_all_articulations() if id(a) not in rob and a.get_name() not in {env.robot.left_entity.get_name(), env.robot.right_entity.get_name()}
            for l in a.get_links()]
    names = [e.get_name() for e in env.scene.get_all_actors() if e.get_name() not in ("", "table", "wall", "ground")]
    L, O = [], []

    def rec():
        L.append(np.stack([_lp(x) for x in links]))
        O.append(np.asarray([np.asarray(e.get_pose().p, np.float32) for e in env.scene.get_all_actors()
                             if e.get_name() not in ("", "table", "wall", "ground")] + [_lp(x) for x in arts], np.float32).reshape(-1, 3))
    env._take_picture = rec
    env.play_once()
    ok = bool(env.check_success())
    env.close_env(clear_cache=k % args["clear_cache_freq"] == 0)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez(p + ".tmp.npz", links=np.concatenate(L), objs=np.concatenate(O), names=np.array(names), ok=ok)
    os.replace(p + ".tmp.npz", p)
    return p


# ---------------- DR v3 ----------------

def _overlap(r, x, y, a):  # as RoboTwin's check_overlap: footprint circle intersects rectangle [x0, y0, x1, y1]
    dx = max(a[0] - x, 0, x - a[2])
    dy = max(a[1] - y, 0, y - a[3])
    return dx * dx + dy * dy <= r * r


def apply_dr3(env, r, sw, p=0.9):
    """Call after setup, before play_once; only the independent generator r is used (never the global numpy RNG).
    sw = sweep() result. -> parameter dict (tex / light / dist)."""
    import sapien
    cat, dtd = catalog()
    on = r.random(3) < p
    if not on.any():
        on[r.integers(3)] = True
    s = {}
    if on[0]:
        s["tex"] = {}
        for name, x in (("table", env.table), ("wall", env.wall)):
            u = r.random()
            if u < 0.45 and dtd:
                fp_ = dtd[int(r.integers(len(dtd)))]
                s["tex"][name] = {"dtd": os.path.relpath(fp_, ASSETS)}
                t = sapien.render.RenderTexture2D(fp_)
            elif u < 0.9:
                sd = int(r.integers(2 ** 31))
                s["tex"][name] = {"nat": sd}
                t = sapien.render.RenderTexture2D(_nat_png(sd))
            else:
                s["tex"][name] = {"rgb": _pal(r, 1)[0].round(3).tolist()}
                t = None
            for sh in RR._ent(x).find_component_by_type(sapien.render.RenderBodyComponent).render_shapes:
                m = sh.get_material()
                if t is not None:
                    m.set_base_color_texture(t)
                    m.base_color = [1, 1, 1, 1]
                else:
                    m.base_color = [*s["tex"][name]["rgb"], 1]
                m.roughness = float(r.uniform(0.3, 0.9))
    if on[1]:
        def col():
            c = r.random(3) if r.random() < 0.7 else np.eye(3)[r.integers(3)] * 0.8 + 0.2 * r.random(3)
            return (c * r.uniform(0.3, 1.5)).round(3).tolist()
        s["light"] = {"dir": [col() for _ in env.direction_light_lst], "point": [col() for _ in env.point_light_lst],
                      "amb": (r.uniform(0.1, 0.7) * (0.7 + 0.3 * r.random(3))).round(3).tolist()}
        for L, c in zip(env.direction_light_lst, s["light"]["dir"]):
            L.set_color(c)
        for L, c in zip(env.point_light_lst, s["light"]["point"]):
            L.set_color(c)
        env.scene.set_ambient_light(s["light"]["amb"])
    if on[2]:
        bx, by, z0 = env.table_xy_bias[0], env.table_xy_bias[1], 0.74 + env.table_z_bias
        links, objs = sw["links"], sw["objs"]
        areas = [a for a in (env.prohibited_area or []) if len(a) == 4]
        placed, s["dist"] = [], []
        for _ in range(int(r.integers(6, 13))):
            for _try in range(60):
                o = cat[int(r.integers(len(cat)))]
                x, y = bx + r.uniform(-0.57, 0.57), by + r.uniform(-0.32, 0.32)
                rr, hh = o["r"], o["h"]
                if any(_overlap(rr, x, y, a) for a in areas):
                    continue
                if any(np.hypot(x - q[0], y - q[1]) < rr + q[2] + 0.01 for q in placed):
                    continue
                dl = np.hypot(links[:, 0] - x, links[:, 1] - y)
                if ((dl < rr + 0.06) & (links[:, 2] < z0 + hh + 0.08)).any():
                    continue
                if (np.hypot(objs[:, 0] - x, objs[:, 1] - y) < rr + 0.06).any():
                    continue
                break
            else:
                continue
            yaw = float(r.uniform(0, 2 * np.pi))
            b = env.scene.create_actor_builder()
            b.add_visual_from_file(os.path.join(ASSETS, o["path"]), pose=sapien.Pose(o["off"], o["q"]))
            g = b.build_static(name=f"dr3_distractor_{len(s['dist'])}")  # render body only, no collision shape: physics unchanged
            g.set_pose(sapien.Pose([x, y, z0], [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]))
            placed.append((x, y, rr))
            s["dist"].append({"asset": o["path"], "xy": [round(x, 3), round(y, 3)], "yaw": round(yaw, 3)})
    return s


def dr3_fast(task, v, k, keys, stride, img, out):
    """Replay clean demo k of `task` under DR variant v, photograph only the `keys` cameras at every stride-th saving point
    (JPEG round trip as the collector, then to256), record qpos at every saving point -> RR.fast_path npz."""
    swp = sweep(task, k)
    with np.load(swp) as z:
        sw = {"links": z["links"], "objs": z["objs"]}
    env, args, sdir, seed = _start(task, k)
    env.save_dir = os.path.join(out, ".scratch", task)
    prm = apply_dr3(env, np.random.default_rng([100 + v, k, zlib.crc32(task.encode())]), sw)
    c = env.cameras
    cams = {"rgb": c.static_camera_list[c.static_camera_name.index("head_camera")], "wl": c.left_camera, "wr": c.right_camera}
    fr, qs, n = {x: [] for x in keys}, [], [0]

    def take():
        if n[0] % stride == 0:
            env._update_render()
            for x in keys:
                cams[x].take_picture()
            for x in keys:
                fr[x].append(RR.to256(RR.jpeg(np.ascontiguousarray((cams[x].get_picture("Color") * 255).clip(0, 255).astype(np.uint8)[:, :, :3])), img))
        qs.append(np.asarray(env.robot.get_left_arm_jointState() + env.robot.get_right_arm_jointState(), np.float32))
        n[0] += 1
    env._take_picture = take
    env.play_once()
    ok = bool(env.check_success())
    env.close_env(clear_cache=k % args["clear_cache_freq"] == 0)
    ins = json.load(open(os.path.join(sdir, "instruction", f"episode_{k:07d}.json"), encoding="utf-8"))
    op = RR.fast_path(out, task, 1000 * v + k, tuple(keys))
    os.makedirs(os.path.dirname(op), exist_ok=True)
    meta = {"task": task, "k": k, "v": v, "seed": seed, "ok": ok, "stride": stride, "n": n[0], "seen": ins["seen"], "unseen": ins.get("unseen", []),
            "dr": "v3", **prm}
    with open(op + ".tmp", "wb") as fh:
        np.savez(fh, qpos=np.stack(qs), meta=np.array(json.dumps(meta, ensure_ascii=False)), **{x: np.stack(y) for x, y in fr.items()})
    os.replace(op + ".tmp", op)
    return ok


RR.dr3_fast, RR.sweep_rh = dr3_fast, sweep  # render_robotwin.Workers looks functions up by name in render_robotwin's globals


def main():
    global ASSETS, SWEEP
    p = argparse.ArgumentParser(description="RoboTwin 3D domain-randomised re-rendering of the clean demonstrations (v3).")
    p.add_argument("cmd", choices=["catalog", "sweep", "drfast"])
    p.add_argument("--assets", default=ASSETS, help="asset root (ycb/, gso/, dtd/, catalog.json, tex_cache/)")
    p.add_argument("--sweep", default=SWEEP, help="directory of the swept-volume replays")
    p.add_argument("--tasks", nargs="+", default=["all"]); p.add_argument("--variants", default="1,2,3")
    p.add_argument("--keys", default="rgb", help="cameras to render: rgb (head) or wl,wr (both wrists, same scene)")
    p.add_argument("--out", default="", help="drfast: output root of the npz files")
    p.add_argument("--workers", type=int, default=8); p.add_argument("--gpus", default="")
    a = p.parse_args()
    ASSETS, SWEEP = os.path.abspath(a.assets) if a.assets else "", os.path.abspath(a.sweep) if a.sweep else ""
    os.environ["SWIFTWAM_DR_ASSETS"], os.environ["SWIFTWAM_DR_SWEEP"] = ASSETS, SWEEP  # inherited by the spawned workers
    assert ASSETS, "--assets is required"
    if a.cmd == "catalog":
        return build_catalog()
    assert SWEEP, "--sweep is required"
    tasks = sorted(os.listdir(os.path.join(RR.RT, "data", "demo_clean"))) if a.tasks == ["all"] else a.tasks
    keys = tuple(a.keys.split(","))
    if a.cmd == "sweep":  # swept-volume replays only (no rendering, no textures); v recorded as 0
        todo = [(t, 0, k) for t in tasks for k in range(50) if not os.path.exists(f"{SWEEP}/{t}/{k}.npz")]
    else:
        assert a.out, "drfast needs --out"
        out = os.path.abspath(a.out)
        todo = [(t, v, k) for v in map(int, a.variants.split(",")) for t in tasks for k in range(50)
                if not os.path.exists(RR.fast_path(out, t, 1000 * v + k, keys))]
    todo = sorted(todo, key=lambda j: (j[0], j[2], j[1]))  # the variants of one (task, k) next to each other: one sweep replay
    print(f"{len(todo)} jobs", flush=True)
    RR.rt_path()
    # a call running > 30 min restarts its worker; workers are replaced after 30 calls (SAPIEN memory grows)
    W, t0, tries, nok, nbad = RR.Workers(a.workers, 1800, [g for g in a.gpus.split(",") if g], 30), time.time(), {}, 0, 0
    try:
        while todo or W.busy():
            while todo and W.free():
                j = todo.pop(0)
                if a.cmd == "sweep":
                    W.submit(j, "sweep_rh", (j[0], j[2]))
                    continue
                if os.path.exists(RR.fast_path(out, j[0], 1000 * j[1] + j[2], keys)) and not tries.get(j):
                    continue
                W.submit(j, "dr3_fast", (j[0], j[1], j[2], keys, 2, 256, out))
            for (t, v, k), st, r in W.poll():
                if st != "ok" and tries.get((t, v, k), 0) < 2:
                    tries[(t, v, k)] = tries.get((t, v, k), 0) + 1
                    todo.insert(0, (t, v, k))
                nok += st == "ok" and bool(r)
                nbad += st == "ok" and not r
                print(f"{t} v{v} ep {k} {('ok' if r else 'replay failed') if st == 'ok' else st + ' ' + str(r or '')} "
                      f"({time.time() - t0:.0f}s, ok {nok}, replay failed {nbad})", flush=True)
    finally:
        W.close()
    print(f"DR3_DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
