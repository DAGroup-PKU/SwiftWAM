"""RoboTwin 2D-augmented root: the 7,500 3D re-rendered rows of the 3D root are replaced by offline 2D pixel augmentations of the clean demo with the
same (task, k): row order, demo ids (1000 * v + k), actions, proprioception, h5 and instruction tables are those of the source
root; only features of augmented rows differ. Augmented frames are never written to disk: they are encoded right away.

  python -m swiftwam.datagen.rt2d build    --src <rt_3d root> --out <rt_2d root>   # meta / h5 / params / patch bank
  python -m swiftwam.datagen.rt2d feats    --src <rt_3d root> --out <rt_2d root>   # feature files; clean rows copied from the source
  python -m swiftwam.datagen.rt2d encode   --src <rt_3d root> --out <rt_2d root> [--shard i --nshard n]   # augment + encode
  python -m swiftwam.encode --data <rt_2d root> --encoder dinov2_vits14 --views wl,wr --view_name hwf --mmap_parts   # multi-view root
The source root needs meta/ (with src_h5.json pointing at the clean HDF5), text/flan-t5-large_seen64.pt and the clean-row features
feats/<enc>{,_wl,_wr} of --encoder. Encoding = the source root's encoding: torch.compile + batches padded to 512 + bf16 autocast.
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from . import aug2d

KEYS = ("rgb", "wl", "wr")  # head / left wrist / right wrist


def fd(enc):  # feature directories per camera
    return {"rgb": enc, "wl": enc + "_wl", "wr": enc + "_wr"}


def strip(info):  # per-view info without the sharding keys of a view root
    return {k: v for k, v in info.items() if k not in ("parts", "base")}


def meta_src(src):
    ix = dict(np.load(src / "meta/index.npz"))
    tasks = json.loads((src / "meta/tasks.json").read_text())
    sh = json.loads((src / "meta/src_h5.json").read_text())
    return ix, tasks, sh


def clean_row(ix):  # (task_id, k) -> row of the clean demo
    return {(int(t), int(d)): r for r, (t, d) in enumerate(zip(ix["task_id"], ix["demo"])) if d < 1000}


def copy_rows(src, dst, pairs, chunk=4096):  # row copy: pairs = [(src start, dst start, length)]
    S = np.load(src, mmap_mode="r")
    D = np.load(dst, mmap_mode="r+")
    for a, b, n in pairs:
        for j in range(0, n, chunk):
            m = min(chunk, n - j)
            D[b + j:b + j + m] = S[a + j:a + j + m]
    D.flush()


def build_bank(out, ix, tasks, sh):  # patch bank: per task 4 clean demos, one frame each (head; wrists alternate), fixed seeds
    from ..render_robotwin import read_frames
    cr = clean_row(ix)
    bank = {"head": ([], []), "wrist": ([], [])}
    for t in range(len(tasks)):
        r = np.random.default_rng([t, aug2d.PROFILES["robotwin"]["seed0"], 99])
        for j, k in enumerate(r.choice(50, 4, replace=False)):
            p = sh["paths"][cr[(t, int(k))]]
            for kind, key in (("head", "rgb"), ("wrist", ("wl", "wr")[j % 2])):
                fr = read_frames(p, key, 2, 256)
                bank[kind][0].append(fr[int(r.integers(len(fr)))])
                bank[kind][1].append(t)
    np.savez(out / "meta/a2d_bank.npz", **{f"{k}_img": np.stack(v[0]) for k, v in bank.items()}, **{f"{k}_task": np.array(v[1]) for k, v in bank.items()})


def load_bank(out):
    z = np.load(out / "meta/a2d_bank.npz")
    return {k: {"img": z[f"{k}_img"], "task": z[f"{k}_task"]} for k in ("head", "wrist")}


def write_h5(src, root, tasks, rows, k_of):  # h5/robotwin/<task>_demo.hdf5: every demo gets the 16.7 Hz waypoints of its clean source
    import h5py
    hd = root / "h5/robotwin"
    hd.mkdir(parents=True, exist_ok=True)
    for t, name in enumerate(tasks):
        with h5py.File(src / f"h5/robotwin/{name['task']}_demo.hdf5", "r") as fi, h5py.File(hd / f"{name['task']}_demo.hdf5.tmp", "w") as fo:
            for d in rows[t]:
                fo[f"data/demo_{d}/actions"] = fi[f"data/demo_{k_of(d)}/actions"][()]
        os.replace(hd / f"{name['task']}_demo.hdf5.tmp", hd / f"{name['task']}_demo.hdf5")


def build(a):
    src, out = Path(a.src), Path(a.out)
    ix, tasks, sh = meta_src(src)
    dm, tid, st, ln = ix["demo"], ix["task_id"], ix["demo_start"], ix["demo_len"]
    assert (st == np.concatenate([[0], np.cumsum(ln)[:-1]])).all()
    assert sorted(set((dm // 1000).tolist())) == [0, 1, 2, 3], "the source root must hold clean demos and DR variants 1..3"
    cr = clean_row(ix)
    par = np.array([cr[(int(t), int(d) % 1000)] for t, d in zip(tid, dm)])
    assert (ln == ln[par]).all()
    if (out / "meta").exists() and not a.force:
        raise SystemExit(f"{out}/meta exists (--force rewrites meta / h5; existing feature files are never rewritten)")
    for d in ("meta/states", "text", "h5"):
        (out / d).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / "meta/index.npz", out / "meta/index.npz")
    shutil.copyfile(src / "meta/tasks.json", out / "meta/tasks.json")
    tf = out / "text/flan-t5-large_seen64.pt"
    if not tf.is_symlink():
        os.symlink((src / "text/flan-t5-large_seen64.pt").resolve(), tf)
    src_fr = np.concatenate([np.arange(st[par[r]], st[par[r]] + ln[r]) for r in range(len(dm))])  # frame -> clean source frame
    for f in ("actions.npy", "states/qpos.npy"):
        np.save(out / f"meta/{f}", np.load(src / f"meta/{f}")[src_fr])
    prm = {}  # parameters of the augmented rows (v = 1..3)
    for r in range(len(dm)):
        if dm[r] >= 1000:
            prm[f"{int(tid[r])}_{int(dm[r])}"] = aug2d.draw(tasks[tid[r]]["task"], int(dm[r]) % 1000, int(dm[r]) // 1000, "robotwin")
    json.dump(prm, open(out / "meta/a2d_params.json", "w"))
    write_h5(src, out, tasks, [dm[tid == t].tolist() for t in range(len(tasks))], lambda d: d % 1000)
    print("meta / h5 written", flush=True)
    if not (out / "meta/a2d_bank.npz").exists():
        build_bank(out, ix, tasks, sh)
    print(f"build done: {out}", flush=True)


def feats(a):  # per-view feature files of the new root: clean rows copied from the source, augmented rows zero until encoded
    src, out, F = Path(a.src), Path(a.out), fd(a.encoder)
    ix, _, _ = meta_src(src)
    dm, st, ln = ix["demo"], ix["demo_start"], ix["demo_len"]
    N, pairs = int(ln.sum()), [(int(st[r]), int(st[r]), int(ln[r])) for r in range(len(dm)) if dm[r] < 1000]
    for key in KEYS:
        d = out / f"feats/{F[key]}"
        d.mkdir(parents=True, exist_ok=True)
        info = strip(json.loads((src / f"feats/{F[key]}/info.json").read_text()))
        assert info["grid"] == [16, 16] and info["dim"] == 384, info
        (d / "info.json").write_text(json.dumps(info))
        if (d / "feats.npy").exists():
            print(f"{d}/feats.npy exists, skipped", flush=True)
            continue
        np.lib.format.open_memmap(d / "feats.npy.tmp", mode="w+", dtype=np.float16, shape=(N, 256, 384)).flush()
        copy_rows(src / f"feats/{F[key]}/feats.npy", d / "feats.npy.tmp", pairs)
        os.replace(d / "feats.npy.tmp", d / "feats.npy")
        print(f"{d}: {N} frames, clean rows copied", flush=True)


class Eps:  # DataLoader item = the three views of one clean demo (collector HDF5 -> to256, as the source root)
    def __init__(s, rows, paths, ln): s.rows, s.paths, s.ln = rows, paths, ln
    def __len__(s): return len(s.rows)

    def __getitem__(s, i):
        import torch
        from ..render_robotwin import read_frames
        r = s.rows[i]
        xs = [read_frames(s.paths[r], key, 2, 256) for key in KEYS]
        assert all(len(x) == s.ln[r] for x in xs), (s.paths[r], [x.shape for x in xs], int(s.ln[r]))
        return r, [torch.from_numpy(x) for x in xs]


def encoder(src, enc, dev):
    """Same function as the source root's encoding (encode.py --compile --bs 512): torch.compile, batches padded to 512.
    Returns f(uint8 (n,H,W,3)) -> fp16 (n any, chunks of 512); the caller provides the bf16 autocast."""
    import torch
    from ..encode import ENCODERS
    hf, load = ENCODERS[enc]
    info = json.loads((src / f"feats/{enc}/info.json").read_text())
    fc = torch.compile(load(hf, info["layers"], info["img"], dev))

    def run(x, bs=512):
        out = []
        for j in range(0, len(x), bs):
            z = x[j:j + bs]
            n = len(z)
            if n < bs:
                z = torch.cat([z, z.new_zeros(bs - n, *z.shape[1:])])
            out.append(fc(z)[:n])
        return torch.cat(out)
    return run


def encode(a):
    """Augment + encode; writes the augmented rows (v = 1..3) of every view. Progress per shard in meta/a2d_log_<enc>/
    (done_<shard>.txt, log_<shard>.jsonl with the patches actually placed); finished demos are skipped on restart."""
    import torch
    from torch.utils.data import DataLoader
    src, out, F = Path(a.src), Path(a.out), fd(a.encoder)
    ix, tasks, sh = meta_src(src)
    dm, tid, st, ln = ix["demo"], ix["task_id"], ix["demo_start"], ix["demo_len"]
    oi = np.load(out / "meta/index.npz")
    assert all((oi[k] == ix[k]).all() for k in ix), "index of the 2D root differs from the source root"
    row = {(int(t), int(d)): r for r, (t, d) in enumerate(zip(tid, dm))}
    prm = json.loads((out / "meta/a2d_params.json").read_text())
    bank = load_bank(out)
    lg = out / "meta" / f"a2d_log_{a.encoder}"
    lg.mkdir(parents=True, exist_ok=True)
    done = {int(x) for f in lg.glob("done_*.txt") for x in f.read_text().split()}
    todo = [r for r in range(len(dm)) if dm[r] < 1000 and r % a.nshard == a.shard and r not in done]
    print(f"[shard {a.shard}/{a.nshard}] {len(todo)} clean demos to do ({len(done)} done)", flush=True)
    if not todo:
        return
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    fwd = encoder(src, a.encoder, dev)
    M = {key: np.load(out / f"feats/{F[key]}/feats.npy", mmap_mode="r+") for key in KEYS}
    tag = f"{a.shard}of{a.nshard}"
    fdone, flog = open(lg / f"done_{tag}.txt", "a"), open(lg / f"log_{tag}.jsonl", "a")
    t0, nf = time.time(), 0
    dl = DataLoader(Eps(todo, sh["paths"], ln), batch_size=None, num_workers=a.workers, prefetch_factor=2 if a.workers else None)
    with torch.inference_mode():
        for n_, (r, xs) in enumerate(dl):
            t, k = int(tid[r]), int(dm[r])
            xs = [x.to(dev, non_blocking=True) for x in xs]
            eps = [aug2d.Ep(x) for x in xs]
            for v in (1, 2, 3):
                ys, rec = aug2d.augment(xs, prm[f"{t}_{1000 * v + k}"], t, eps, bank, dev, "robotwin")
                o = int(st[row[(t, 1000 * v + k)]])
                for key, y in zip(KEYS, ys):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        f = fwd(y)
                    assert torch.isfinite(f).all() and f.shape == (int(ln[r]), 256, 384), (t, k, v, key, f.shape)
                    M[key][o:o + len(f)] = f.cpu().numpy()
                    nf += len(f)
                flog.write(json.dumps({"row": int(r), "task": t, "k": k, "v": v, **rec}) + "\n")
            flog.flush()
            fdone.write(f"{r}\n")
            fdone.flush()
            if n_ % 20 == 0:
                print(f"[shard {a.shard}] {n_ + 1} demos, {nf} frames, {nf / (time.time() - t0):.0f} fps", flush=True)
    for m in M.values():
        m.flush()
    print(f"[shard {a.shard}] done: {nf} frames, {nf / (time.time() - t0):.0f} fps", flush=True)


def main():
    p = argparse.ArgumentParser(description="RoboTwin 2D-augmented root (offline 2D pixel augmentation).")
    p.add_argument("cmd", choices=["build", "feats", "encode"])
    p.add_argument("--src", required=True, help="source root (clean + 3D DR, with clean-row features)")
    p.add_argument("--out", required=True, help="output 2D root")
    p.add_argument("--encoder", default="dinov2_vits14", choices=["dinov2_vits14", "dinov3_vits16"])
    p.add_argument("--force", action="store_true")
    p.add_argument("--shard", type=int, default=0); p.add_argument("--nshard", type=int, default=1)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    {"build": build, "feats": feats, "encode": encode}[a.cmd](a)


if __name__ == "__main__":
    main()
