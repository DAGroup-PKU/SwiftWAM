"""LIBERO clean (std) and 2D-augmented roots.

  std    : <std root> = render_libero output (render/ + meta/) + text tables; its features are the clean rows of the 2D root.
  build2d: <2d root> = the 2,000 clean demos followed by K = 4 offline 2D augmented copies of each (v = 1..4, one block per v in
           clean order): meta (index columns aug / clean_row), parameter table, patch bank, feature shards
           feats/<enc>{,_wrist}/part_000.npy (clean) + part_001.npy (augmented) and the two-view root feats/<enc>xw.
  encode2d: augments and encodes (clean rows too); eager encoder + bf16 autocast, as the online encoder at inference.
  stdview: std root features -> symlinks to the 2D root's clean shard.
  norm   : two-view norm (head rows: data.Feats algorithm; wrist rows) -> feats/<enc>_wrist/norm.pt.

  python -m swiftwam.datagen.libero build2d  --std S --out O
  python -m swiftwam.datagen.libero encode2d --std S --out O [--shard i --nshard n]
  python -m swiftwam.datagen.libero stdview  --std S --out O
  python -m swiftwam.datagen.libero norm --root O      (and --root S)
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from . import aug2d

KEYS = ("rgb", "wrist")  # agentview / robot0_eye_in_hand
K = 4  # augmented copies per clean demo
TXT = "flan-t5-large_orig64"
ENC = "dinov2_vits14"  # features of the LIBERO roots
ENCI = {"encoder": ENC, "layers": [3, 6, 9, 12], "grid": [16, 16], "dim": 384, "img": 224}


def fd(enc):
    return {"rgb": enc, "wrist": enc + "_wrist"}


def tkey(tasks, t):
    return f"{tasks[t]['suite']}/{tasks[t]['task']}"


def frames(std, tasks, t, d, key):
    """Clean demo (t, d), one view: uint8 (n,256,256,3) from the render_libero npz (key rgb or wrist)."""
    with np.load(Path(std) / "render" / tasks[t]["suite"] / tasks[t]["task"] / f"demo_{d:03d}.npz") as z:
        return z[key]


def meta_std(std):
    return dict(np.load(Path(std) / "meta/index.npz")), json.loads((Path(std) / "meta/tasks.json").read_text())


def layout(ix):
    """Rows of the 2D root: the clean rows (std root order) first, then one block per v = 1..K (clean order). -> (clean row, v)"""
    n = len(ix["demo"])
    par = np.concatenate([np.arange(n)] + [np.arange(n)] * K)
    vv = np.concatenate([np.zeros(n, np.int64)] + [np.full(n, v) for v in range(1, K + 1)])
    return par, vv


def build_bank(std, out, ix, tasks):  # patch bank: per task 4 clean demos, one head frame + one wrist frame each, fixed seeds
    bank = {"head": ([], []), "wrist": ([], [])}
    row = {(int(t), int(d)): r for r, (t, d) in enumerate(zip(ix["task_id"], ix["demo"]))}
    for t in range(len(tasks)):
        r = np.random.default_rng([t, aug2d.PROFILES["libero"]["seed0"], 99])
        for k in r.choice(50, 4, replace=False):
            assert (t, int(k)) in row
            for kind, key in (("head", "rgb"), ("wrist", "wrist")):
                fr = frames(std, tasks, t, int(k), key)
                bank[kind][0].append(fr[int(r.integers(len(fr)))])
                bank[kind][1].append(t)
    np.savez(out / "meta/a2d_bank.npz", **{f"{k}_img": np.stack(v[0]) for k, v in bank.items()}, **{f"{k}_task": np.array(v[1]) for k, v in bank.items()})


def load_bank(out):
    z = np.load(out / "meta/a2d_bank.npz")
    return {k: {"img": z[f"{k}_img"], "task": z[f"{k}_task"]} for k in ("head", "wrist")}


def build2d(a):
    std, out, F = Path(a.std), Path(a.out), fd(ENC)
    ix, tasks = meta_std(std)
    n = len(ix["demo"])
    st, ln = ix["demo_start"], ix["demo_len"]
    assert (st == np.concatenate([[0], np.cumsum(ln)[:-1]])).all() and ("aug" not in ix or (ix["aug"] == 0).all())
    if (out / "meta").exists() and not a.force:
        raise SystemExit(f"{out}/meta exists (--force rewrites meta; existing feature files are never rewritten)")
    par, vv = layout(ix)
    L = ln[par]
    S = np.concatenate([[0], np.cumsum(L)[:-1]]).astype(np.int64)
    N = int(L.sum())
    (out / "meta/states").mkdir(parents=True, exist_ok=True)
    (out / "text").mkdir(exist_ok=True)
    nix = {k: v[par].copy() for k, v in ix.items() if k not in ("demo_start", "demo_len")}
    nix.update(aug=(vv > 0).astype(np.int8), demo_start=S, demo_len=L.astype(np.int64), clean_row=par.astype(np.int64))
    np.savez(out / "meta/index.npz", **nix)
    (out / "meta/tasks.json").write_text((std / "meta/tasks.json").read_text())
    tf = out / f"text/{TXT}.pt"
    if not tf.is_symlink():
        os.symlink((std / f"text/{TXT}.pt").resolve(), tf)
    src_fr = np.concatenate([np.arange(st[p], st[p] + ln[p]) for p in par])  # frame of the new root -> clean source frame
    for f in ["actions.npy"] + [f"states/{q.name}" for q in sorted((std / "meta/states").glob("*.npy"))]:
        np.save(out / f"meta/{f}", np.load(std / f"meta/{f}")[src_fr])
    prm = {}
    for r in range(len(par)):
        if vv[r] > 0:
            t, k = int(nix["task_id"][r]), int(nix["demo"][r])
            prm[f"{t}_{k}_{int(vv[r])}"] = aug2d.draw(tkey(tasks, t), k, int(vv[r]), "libero")
    json.dump(prm, open(out / "meta/a2d_params.json", "w"))
    N0 = int(ln.sum())
    parts = [[0, n, 0, N0], [n, len(par), N0, N]]
    base = dict(ENCI, parts=parts)
    for key in KEYS:
        d = out / f"feats/{F[key]}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "info.json").write_text(json.dumps(base))
        for nm, m in (("part_000.npy", N0), ("part_001.npy", N - N0)):
            if not os.path.lexists(d / nm):
                np.lib.format.open_memmap(d / (nm + ".tmp"), mode="w+", dtype=np.float16, shape=(m, 256, 384)).flush()
                os.replace(d / (nm + ".tmp"), d / nm)
    (out / f"feats/{ENC}xw").mkdir(exist_ok=True)
    (out / f"feats/{ENC}xw/info.json").write_text(json.dumps(dict(base, base=ENC, views=[F["rgb"], F["wrist"]])))
    print(f"meta / feature shards: {len(par)} demos, {N} frames (clean {n} / {N0})", flush=True)
    if not (out / "meta/a2d_bank.npz").exists():
        build_bank(std, out, ix, tasks)
    print(f"build2d done: {out}", flush=True)


class Eps:  # DataLoader item = both views of one clean demo
    def __init__(s, std, rows, ix, tasks): s.std, s.rows, s.ix, s.tasks = std, rows, ix, tasks
    def __len__(s): return len(s.rows)

    def __getitem__(s, i):
        import torch
        r = s.rows[i]
        t, d, n = int(s.ix["task_id"][r]), int(s.ix["demo"][r]), int(s.ix["demo_len"][r])
        xs = [frames(s.std, s.tasks, t, d, key) for key in KEYS]
        assert all(len(x) == n for x in xs), (r, [x.shape for x in xs], n)
        return r, [torch.from_numpy(x) for x in xs]


def encoder(out, enc, dev):
    """Closed-loop online encoder: ENCODERS[base], built with the root's info (layers / img), eager (no compile); TF32 left at
    the process default. f(uint8 (n,H,W,3)) -> fp16 in chunks of 512; the caller provides the bf16 autocast."""
    import torch
    from ..encode import ENCODERS
    info = json.loads((out / f"feats/{enc}/info.json").read_text())
    hf, load = ENCODERS[info.get("base", info.get("encoder", enc))]
    f0 = load(hf, info["layers"], info["img"], dev)

    def run(x, bs=512):
        return torch.cat([f0(x[j:j + bs]) for j in range(0, len(x), bs)])
    return run


def encode2d(a):
    """Augment + encode: clean rows into part_000, augmented rows into part_001 (processes write disjoint rows).
    Progress per shard in meta/a2d_log_<enc>/ (done_*.txt, log_*.jsonl with the patches actually placed)."""
    import torch
    from torch.utils.data import DataLoader
    std, out, F = Path(a.std), Path(a.out), fd(ENC)
    ix, tasks = meta_std(std)
    oi = dict(np.load(out / "meta/index.npz"))
    par, vv = layout(ix)
    assert np.array_equal(oi["clean_row"], par)
    S, N0 = oi["demo_start"], int(ix["demo_len"].sum())
    row = {(int(p), int(v)): r for r, (p, v) in enumerate(zip(par, vv))}
    prm = json.loads((out / "meta/a2d_params.json").read_text())
    bank = load_bank(out)
    lg = out / "meta" / f"a2d_log_{ENC}"
    lg.mkdir(parents=True, exist_ok=True)
    done = {int(x) for f in lg.glob("done_*.txt") for x in f.read_text().split()}
    todo = [r for r in range(len(ix["demo"])) if r % a.nshard == a.shard and r not in done]
    print(f"[shard {a.shard}/{a.nshard}] {len(todo)} clean demos to do ({len(done)} done)", flush=True)
    if not todo:
        return
    dev = torch.device("cuda")
    fwd = encoder(out, ENC, dev)
    M = {key: np.load(out / f"feats/{F[key]}/part_001.npy", mmap_mode="r+") for key in KEYS}
    M0 = {key: np.load(out / f"feats/{F[key]}/part_000.npy", mmap_mode="r+") for key in KEYS}
    tag = f"{a.shard}of{a.nshard}"
    fdone, flog = open(lg / f"done_{tag}.txt", "a"), open(lg / f"log_{tag}.jsonl", "a")
    t0, nf = time.time(), 0
    dl = DataLoader(Eps(std, todo, ix, tasks), batch_size=None, num_workers=a.workers, prefetch_factor=2 if a.workers else None)
    with torch.inference_mode():
        for n_, (r, xs) in enumerate(dl):
            t, k, n = int(ix["task_id"][r]), int(ix["demo"][r]), int(ix["demo_len"][r])
            xs = [x.to(dev, non_blocking=True) for x in xs]
            eps = [aug2d.Ep(x) for x in xs]
            assert int(S[r]) + n <= N0
            for key, x in zip(KEYS, xs):  # clean row: no transform, same encoder
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    f = fwd(x)
                assert torch.isfinite(f).all() and f.shape == (n, 256, 384), (t, k, 0, key, f.shape)
                M0[key][int(S[r]):int(S[r]) + n] = f.cpu().numpy()
                nf += n
            for v in range(1, K + 1):
                ys, rec = aug2d.augment(xs, prm[f"{t}_{k}_{v}"], t, eps, bank, dev, "libero")
                o = int(S[row[(r, v)]]) - N0
                for key, y in zip(KEYS, ys):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        f = fwd(y)
                    assert torch.isfinite(f).all() and f.shape == (n, 256, 384), (t, k, v, key, f.shape)
                    M[key][o:o + n] = f.cpu().numpy()
                    nf += n
                flog.write(json.dumps({"row": int(r), "task": t, "k": k, "v": v, **rec}) + "\n")
            flog.flush()
            fdone.write(f"{r}\n")
            fdone.flush()
            if n_ % 20 == 0:
                print(f"[shard {a.shard}] {n_ + 1} demos, {nf} frames, {nf / (time.time() - t0):.0f} fps", flush=True)
    for m in list(M.values()) + list(M0.values()):
        m.flush()
    print(f"[shard {a.shard}] done: {nf} frames, {nf / (time.time() - t0):.0f} fps", flush=True)


def stdview(a):
    """Clean (std) root features = the clean rows of the 2D root (same frame order): feats/<enc>{,_wrist}/part_000.npy -> 2D root's
    part_000.npy, info with one shard, two-view root feats/<enc>xw."""
    std, out, F = Path(a.std), Path(a.out), fd(ENC)
    ix, _ = meta_std(std)
    n0, N0 = len(ix["demo"]), int(ix["demo_len"].sum())
    oi = dict(np.load(out / "meta/index.npz"))
    for k, v in ix.items():  # clean rows of the 2D root = the std root
        if k not in ("aug",):
            assert np.array_equal(oi[k][:n0], v), k
    parts = [[0, n0, 0, N0]]
    for key in KEYS:
        d = std / f"feats/{F[key]}"
        d.mkdir(parents=True, exist_ok=True)
        si = json.loads((out / f"feats/{F[key]}/info.json").read_text())
        si["parts"] = parts
        (d / "info.json").write_text(json.dumps(si))
        src = (out / f"feats/{F[key]}/part_000.npy").resolve()
        assert np.load(src, mmap_mode="r").shape == (N0, 256, 384)
        if not os.path.lexists(d / "part_000.npy"):
            os.symlink(src, d / "part_000.npy")
    xi = json.loads((out / f"feats/{ENC}xw/info.json").read_text())
    xi["parts"] = parts
    (std / f"feats/{ENC}xw").mkdir(exist_ok=True)
    (std / f"feats/{ENC}xw/info.json").write_text(json.dumps(xi))
    print(f"stdview done: {std}", flush=True)


def wrist_rows(wl, st, ln, sp, n_max=20000, per_demo=20):
    """Wrist statistics: training demos in a fixed-seed (0) permutation, the first <= per_demo frames of each, until >= n_max
    frames. wl(frame indices) -> (n, T, D). -> (mu (D,), sd (D,), n frames used)."""
    import torch
    rng = np.random.default_rng(0)
    tr = [i for i in range(len(ln)) if sp[i] == 0]
    xs, n = [], 0
    for i in rng.permutation(tr):
        l = int(min(ln[i], per_demo))
        xs.append(wl(torch.arange(int(st[i]), int(st[i] + l))).float())
        n += l
        if n >= n_max:
            break
    x = torch.cat(xs).flatten(0, 1)
    return x.mean(0), x.std(0).clamp_min(1e-6), n


def norm(a):
    """Two-view norm -> <root>/feats/<enc>_wrist/norm.pt (train --norm_from of the two-view stage; an existing file is overwritten):
    rows 0-255 = head norm = data.Feats.load(norm=None) (20,000 training frames drawn with a fixed seed, CPU), rows 256-511 = wrist
    statistics."""
    import torch
    os.environ["SWIFTWAM_FEATS_MMAP"] = "1"
    from ..data import Feats, MmapParts
    O, enc = Path(a.root), ENC
    d = Feats.load(O, enc, a.text, 4, 1, torch.device("cpu"))
    hn = {k: v.float().clone() for k, v in d.norm.items()}
    del d
    ix = np.load(O / "meta/index.npz")
    st, ln, sp = ix["demo_start"], ix["demo_len"], ix["split"]
    inf = json.loads((O / f"feats/{enc}_wrist/info.json").read_text())
    wl = MmapParts(O / f"feats/{enc}_wrist", inf, int(ln.sum()))
    wmu, wsd, n = wrist_rows(wl.read, st, ln, sp)
    wn = {"mu": torch.cat([hn["mu"].expand(256, -1), wmu.expand(256, -1)]), "sd": torch.cat([hn["sd"].expand(256, -1), wsd.expand(256, -1)])}
    torch.save({"norm": wn, "how": f"head rows: data.Feats.load(norm=None) on the {enc} training frames; wrist rows: {n} training frames "
                                    f"(seed 0, <= 20 per demo) of {O.name}"}, O / f"feats/{enc}_wrist/norm.pt")
    print(f"norm: head sd mean {hn['sd'].mean():.4f}; wrist {n} frames sd mean {wsd.mean():.4f}", flush=True)


def main():
    p = argparse.ArgumentParser(description="LIBERO clean / 2D-augmented roots (2D pixel augmentation of the clean demonstrations).")
    p.add_argument("cmd", choices=["build2d", "encode2d", "stdview", "norm"])
    p.add_argument("--std", default="", help="std root (render/ + meta/ + text/)")
    p.add_argument("--out", default="", help="2D root")
    p.add_argument("--root", default="", help="norm: root to compute the two-view norm on")
    p.add_argument("--text", default=TXT, help="norm: text table name (only loaded, not used by the norm)")
    p.add_argument("--force", action="store_true")
    p.add_argument("--shard", type=int, default=0); p.add_argument("--nshard", type=int, default=1)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    {"build2d": build2d, "encode2d": encode2d, "stdview": stdview, "norm": norm}[a.cmd](a)


if __name__ == "__main__":
    main()
