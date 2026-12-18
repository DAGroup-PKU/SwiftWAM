"""Feature datasets. Features stay resident on the training device (normalised, fp16); batches are pure index operations.

Data root layout (docs/DATA.md):
  meta/tasks.json   [{"suite", "task", "language"}, ...]           (list index = task_id)
  meta/index.npz    demo_start, demo_len, task_id, demo, split (0 train / 1 val) [, aug]
  feats/<encoder>/  feats.npy (N, T, D) fp16 in meta frame order, or sharded part_XXX.npy; info.json
                    (a multi-view library has info.json {"views": [<encoder>, ...]}: the views are concatenated along tokens)
  text/<name>.pt    {"emb": (n_task, L, Dt) or (n_task, P, L, Dt) paraphrase table, "mask"[, "demo_row"]}
Environment: SWIFTWAM_FEATS_MMAP=1 reads sharded libraries on demand from local disk; SWIFTWAM_FEATS_CPU=1 keeps features
in host memory; SWIFTWAM_PAIRS_LAZY=1 lowers the peak host memory of the canonicaliser pairs (same result).
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F_


def pool(x, k):  # (B, g*g, D) patch features -> k x k average pooling on the grid -> (B, (g/k)^2, D)
    B, n, D = x.shape
    g = int(round(n ** 0.5))
    y = F_.avg_pool2d(x.float().view(B, g, g, D).permute(0, 3, 1, 2), k)
    return y.permute(0, 2, 3, 1).reshape(B, -1, D).to(x.dtype)


def load_parts(d, info, n):
    """Sharded feature library (info["parts"] = [[demo0, demo1, frame0, frame1], ...], files part_XXX.npy) -> CPU tensor (n, T, D) fp16."""
    T, D = info["grid"][0] * info["grid"][1], info["dim"]
    F = torch.empty((n, T, D), dtype=torch.float16)
    for i, (_, _, f0, f1) in enumerate(info["parts"]):
        m = np.load(Path(d) / f"part_{i:03d}.npy", mmap_mode="r")
        assert m.shape == (f1 - f0, T, D) and m.dtype == np.float16, (i, m.shape, m.dtype)
        for j in range(0, len(m), 4096):
            F[f0 + j:f0 + min(j + 4096, len(m))] = torch.from_numpy(np.array(m[j:j + 4096]))
    return F


class MmapParts:
    """On-demand reader of a local sharded feature library (SWIFTWAM_FEATS_MMAP=1): rows are read with threaded pread
    (consecutive frames merged into one read; goes through the page cache). Returns un-normalised fp16; Feats.get normalises."""

    def __init__(s, d, info, n):
        from concurrent.futures import ThreadPoolExecutor
        T, D = info["grid"][0] * info["grid"][1], info["dim"]
        s.fd, s.off, s.f0 = [], [], []
        for i, (_, _, f0, f1) in enumerate(info["parts"]):
            p = Path(d) / f"part_{i:03d}.npy"
            m = np.load(p, mmap_mode="r")
            assert m.shape == (f1 - f0, T, D) and m.dtype == np.float16, (p, m.shape, m.dtype)
            s.fd.append(os.open(p, os.O_RDONLY)), s.off.append(m.offset), s.f0.append(f0)
        assert f1 == n, (f1, n)
        s.f0, s.rb, s.shape = np.array(s.f0), T * D * 2, (n, T, D)
        s.dtype, s.device, s.ex = torch.float16, torch.device("cpu"), ThreadPoolExecutor(16)

    def __len__(s):
        return s.shape[0]

    def __getitem__(s, ix):  # frame indices of any shape (CPU LongTensor) -> (*ix.shape, T, D) fp16; (ix, slices...) slices the rows
        if isinstance(ix, tuple):
            return s[ix[0]][(slice(None),) * torch.as_tensor(ix[0]).dim() + ix[1:]]
        return s.read(ix)

    def to_dev(s, ix, dev):  # read into a reused pinned buffer (one per thread), then copy to the device
        import threading
        if torch.device(dev).type != "cuda":
            return s.read(ix)
        n, k = ix.numel() * s.rb, threading.get_ident()
        if not hasattr(s, "pins"):
            s.pins = {}
        if k not in s.pins or s.pins[k].numel() < n:
            s.pins[k] = torch.empty(n, dtype=torch.uint8, pin_memory=True)
        return s.read(ix, s.pins[k][:n].numpy()).to(dev)

    def read(s, ix, buf=None):
        ix = torch.as_tensor(ix)
        fl = ix.reshape(-1).numpy()
        out = (np.empty(len(fl) * s.rb, np.uint8) if buf is None else buf).reshape(len(fl), s.rb)
        pt = np.searchsorted(s.f0, fl, "right") - 1
        a = np.flatnonzero(np.r_[True, (np.diff(fl) != 1) | (np.diff(pt) != 0)])  # runs of consecutive frames in one shard
        b = np.r_[a[1:], len(fl)]

        def rd(k):
            i, j, q = a[k], b[k], pt[a[k]]
            buf, o = out[i:j].reshape(-1), s.off[q] + int(fl[i] - s.f0[q]) * s.rb
            while len(buf):
                r = os.preadv(s.fd[q], [buf], o)
                assert r > 0, "read past the end of file"
                buf, o = buf[r:], o + r
        list(s.ex.map(rd, range(len(a))))
        return torch.from_numpy(out.view(np.float16).reshape(*ix.shape, *s.shape[1:]))


class CatViews:
    """Several sharded libraries (MmapParts) with the same frame order, concatenated along tokens (multi-view, on demand).
    Feats treats it like MmapParts (un-normalised fp16; Feats.get normalises); idm.load_wrist sets mu / sd to normalise in to_dev."""

    def __init__(s, stores):
        s.st, s.mu, s.sd = stores, None, None
        s.shape = (len(stores[0]), sum(x.shape[1] for x in stores), stores[0].shape[2])
        s.dtype, s.device = torch.float16, torch.device("cpu")

    def __len__(s):
        return s.shape[0]

    def raw(s, ix, dev):
        return torch.cat([x.to_dev(ix, dev) for x in s.st], -2)

    def to_dev(s, ix, dev):
        return s.raw(ix, dev) if s.mu is None else ((s.raw(ix, dev).float() - s.mu) / s.sd).to(torch.float16)

    def __getitem__(s, ix):
        if isinstance(ix, tuple):
            return s[ix[0]][(slice(None),) * torch.as_tensor(ix[0]).dim() + ix[1:]]
        return torch.cat([x[ix] for x in s.st], -2)


def bal_sampler(data, fr, p_clean, suites=None):
    """train --bal (joint multi-suite training): candidate frames fr (device indices) -> sample(B) returns B frame indices.
    Every batch has the same number of samples per suite (B must be a multiple of the number of suites), tasks are uniform
    within a suite; within a task clean frames (aug == 0) get p_clean and the rest is split between augmented copies
    (aug, demo id < 1000) and generated demos (demo id >= 1000) by their frame counts (a missing group goes back to clean)."""
    root, dev = Path(data.root), fr.device
    ix, tasks = np.load(root / "meta/index.npz"), json.loads((root / "meta/tasks.json").read_text())
    keep = np.isin([tasks[t]["suite"] for t in ix["task_id"]], suites) if suites else np.ones(len(ix["demo"]), bool)  # same as Feats.load
    aug = ix["aug"][keep] > 0 if "aug" in ix.files else np.zeros(int(keep.sum()), bool)
    G = 3
    gn = np.where(~aug, 0, np.where(ix["demo"][keep] >= 1000, 2, 1))
    g = torch.from_numpy(gn).repeat_interleave(data.length).to(dev)
    nt = len(data.task_suite)
    key = data.task_d.to(dev).repeat_interleave(data.length.to(dev))[fr] * G + g[fr]
    o = torch.argsort(key)
    pool_, cnt = fr[o], torch.bincount(key, minlength=G * nt).view(nt, G).double().cpu()
    off = (torch.cumsum(cnt.flatten(), 0) - cnt.flatten()).long().to(dev)
    cg = cnt.flatten().to(dev)
    ss = sorted({data.task_suite[t] for t in range(nt) if cnt[t, 0] > 0})
    tab = [[t for t in range(nt) if data.task_suite[t] == s and cnt[t, 0] > 0] for s in ss]
    mix = torch.zeros(nt, G, dtype=torch.float64)
    for s, ts in zip(ss, tab):
        m = cnt[ts, 1:3].sum(0)
        w = torch.cat([torch.tensor([p_clean], dtype=torch.float64), (1 - p_clean) * m / m.sum()]) if m.sum() > 0 else torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
        for t in ts:
            mix[t] = w * (cnt[t] > 0)
            mix[t, 0] += w[1:][cnt[t, 1:] == 0].sum()
    print("bal: " + "; ".join(f"{s}: {len(ts)} tasks (candidate frames clean / aug / generated "
                              f"{cnt[ts].sum(0).long().tolist()}, first-task mix {[round(float(v), 3) for v in mix[ts[0]]]})" for s, ts in zip(ss, tab)), flush=True)
    mix, nts = mix.float().to(dev), torch.tensor([len(x) for x in tab], device=dev)
    tab = torch.tensor([x + [x[0]] * (max(map(len, tab)) - len(x)) for x in tab], device=dev)

    def sample(B):
        assert B % len(ss) == 0, f"--bal: batch {B} is not a multiple of the number of suites {len(ss)}"
        si = torch.arange(len(ss), device=dev).repeat_interleave(B // len(ss))
        t = tab[si, (torch.rand(B, device=dev) * nts[si]).long()]
        k = t * G + torch.multinomial(mix[t], 1).squeeze(1)
        return pool_[off[k] + (torch.rand(B, device=dev, dtype=torch.float64) * cg[k]).long()]
    return sample


class Feats:
    """Normalised fp16 features: on the device, in host memory (SWIFTWAM_FEATS_CPU=1) or read on demand (SWIFTWAM_FEATS_MMAP=1).
    Batches are index operations only (no DataLoader)."""

    def __init__(s, F, start, length, task, split, temb, tmask, K, delta, device,
                 src=None, root=None, task_suite=None, norm=None, views=1):
        s.K, s.delta, s.device = K, delta, device
        s.start, s.length = torch.as_tensor(start), torch.as_tensor(length)
        s.split_d, s.task_d = torch.as_tensor(split), torch.as_tensor(task).long()
        s.ftask = s.task_d.repeat_interleave(s.length).to(device)  # text-table row of every frame (per-demo tables: see load)
        s.fend = (s.start + s.length).repeat_interleave(s.length).to(device)  # end (exclusive) of every frame's demo
        s.fstart = s.start.repeat_interleave(s.length).to(device)
        s.fsplit = fsplit = s.split_d.repeat_interleave(s.length).to(device)
        s.temb, s.tmask = temb.to(device), tmask.to(device)
        s.task_suite, s._states, s.src, s.root = task_suite, {}, src, root
        # per-channel normalisation (statistics from training frames only; inference uses the norm stored in the checkpoint)
        tr = torch.nonzero(fsplit == 0).squeeze(1)
        g = torch.Generator(device=device).manual_seed(0)  # fixed subsample: identical norm across runs / ranks
        s.mm = isinstance(F, (MmapParts, CatViews))  # on-demand libraries: normalised in Feats.get, not in place
        if norm is None:  # multi-view (views > 1, tokens concatenated by view): per-view statistics -> mu / sd of shape (T, D)
            idx, Tv = tr[torch.randperm(len(tr), device=device, generator=g)[:20000]], F.shape[1] // views
            if isinstance(F, CatViews):  # views may have different token counts
                o = np.cumsum([0] + [x.shape[1] for x in F.st])
                ms = [(x.mean(0), x.std(0).clamp_min(1e-6)) for x in (F[idx.cpu(), o[v]:o[v + 1]].to(device).float().flatten(0, 1) for v in range(views))]
                s.mu, s.sd = (torch.cat([q.expand(int(o[v + 1] - o[v]), -1) for v, q in enumerate(m)]) for m in zip(*ms))
            else:
                ms = [(x.mean(0), x.std(0).clamp_min(1e-6)) for x in (F[idx.to(F.device), v * Tv:(v + 1) * Tv].to(device).float().flatten(0, 1) for v in range(views))]
                s.mu, s.sd = ms[0] if views == 1 else (torch.stack(m).repeat_interleave(Tv, 0) for m in zip(*ms))
            del ms
        else:
            s.mu, s.sd = norm["mu"].to(device), norm["sd"].to(device)
        for i in range(0, 0 if s.mm else len(F), 4096):  # normalise in place in small chunks
            F[i:i + 4096] = ((F[i:i + 4096].to(device).float() - s.mu) / s.sd).to(F.dtype).to(F.device)
        s.f = F
        s.offs = torch.arange(-(K - 1), 1, device=device) * delta  # history offsets relative to the anchor
        fi = torch.arange(len(F), device=device)
        ok = (fi - (K - 1) * delta >= s.start.to(device).repeat_interleave(s.length.to(device))) & (fi + delta < s.fend)
        s.anchors = {sp: torch.nonzero(ok & (fsplit == sp)).squeeze(1) for sp in (0, 1)}
        if device.type == "cuda":
            torch.cuda.empty_cache()

    @property
    def norm(s):
        return {"mu": s.mu.cpu(), "sd": s.sd.cpu()}

    def anchors_h(s, split, H):  # anchors with at least H future frames in their demo
        a = s.anchors[split]
        return a[a + H * s.delta < s.fend[a]]

    def get(s, ix):  # frame indices -> normalised features (on-demand libraries are read and normalised here)
        if s.mm:
            return ((s.f.to_dev(ix.cpu(), s.device).float() - s.mu) / s.sd).to(torch.float16)
        return s.f[ix] if s.f.device == ix.device else s.f[ix.cpu()].to(s.device, non_blocking=True)

    def text(s, task, rand=False):  # paraphrase table (n_task, P, L, Dt): row 0 is the original instruction; rand draws a row
        if s.temb.dim() == 3:
            return s.temb[task], s.tmask[task]
        i = torch.randint(s.temb.shape[1], task.shape, device=task.device) if rand else torch.zeros_like(task)
        return s.temb[task, i], s.tmask[task, i]

    def state(s, key):  # low-dimensional per-frame state meta/states/<key>.npy, in this dataset's frame order (IDM --proprio)
        if key not in s._states:
            arr = np.load(Path(s.root) / "meta/states" / f"{key}.npy", mmap_mode="r")
            s._states[key] = torch.from_numpy(np.ascontiguousarray(arr[s.src])).to(s.device).float().reshape(len(s.src), -1)
        return s._states[key]

    @classmethod
    def load(cls, root, encoder, text, K, delta, device, suites=None, norm=None):
        root = Path(root)
        tasks = json.loads((root / "meta/tasks.json").read_text())
        ix = np.load(root / "meta/index.npz")
        st, ln, tid, sp = ix["demo_start"], ix["demo_len"], ix["task_id"], ix["split"]
        keep = np.ones(len(st), bool) if not suites else np.isin([tasks[t]["suite"] for t in tid], suites)
        st, ln, tid, sp = st[keep], ln[keep], tid[keep], sp[keep]
        info = root / f"feats/{encoder}/info.json"  # info.json with "views": libraries concatenated along tokens (T = sum over views)
        inf = json.loads(info.read_text()) if info.exists() else {}
        vs = inf.get("views", [encoder])
        vinf = [json.loads(q.read_text()) if (q := root / f"feats/{v}/info.json").exists() else {} for v in vs] if len(vs) > 1 else []
        if vinf and all("parts" in x for x in vinf):  # multi-view sharded library: on-demand only
            assert keep.all() and os.environ.get("SWIFTWAM_FEATS_MMAP"), "multi-view sharded libraries need SWIFTWAM_FEATS_MMAP=1 and no --suites filter"
            assert all(x["parts"] == vinf[0]["parts"] and x["dim"] == vinf[0]["dim"] for x in vinf), "views must share shard boundaries and dim"
            F = CatViews([MmapParts(root / f"feats/{v}", x, int(ln.sum())) for v, x in zip(vs, vinf)])
        elif "parts" in inf:  # sharded single-view library: loaded into host memory, or read on demand
            assert keep.all() and len(vs) == 1, "sharded libraries do not support --suites filtering / multiple views"
            if os.environ.get("SWIFTWAM_FEATS_MMAP"):
                F = MmapParts(root / f"feats/{encoder}", inf, int(ln.sum()))
            else:
                F = load_parts(root / f"feats/{encoder}", inf, int(ln.sum()))
                F = F if os.environ.get("SWIFTWAM_FEATS_CPU") else F.to(device)
        else:
            fs = [np.load(root / f"feats/{v}/feats.npy", mmap_mode="r") for v in vs]
            F = torch.empty((int(ln.sum()), sum(f.shape[1] for f in fs), fs[0].shape[2]), dtype=torch.float16,
                            device="cpu" if os.environ.get("SWIFTWAM_FEATS_CPU") else device)
            o = 0
            for a, l in zip(st, ln):  # copy demo by demo
                F[o:o + l] = torch.cat([torch.from_numpy(np.array(f[a:a + l])) for f in fs], 1).to(F.device)
                o += l
        t = torch.load(root / f"text/{text}.pt")
        start = np.concatenate([[0], np.cumsum(ln)[:-1]])
        src = np.concatenate([np.arange(a, a + l) for a, l in zip(st, ln)])
        d = cls(F, start, ln, tid, sp, t["emb"], t["mask"], K, delta, device, src=src, root=root,
                task_suite=[x["suite"] for x in tasks], norm=norm, views=len(vs))
        if "demo_row" in t:  # per-demo instruction table: ftask = text row of every frame (task_d stays the task id)
            d.ftask = t["demo_row"][torch.from_numpy(keep)].long().repeat_interleave(d.length).to(device)
        return d


class _Parts:
    """Read-only view of a sharded library for Pairs: only frame slices inside one shard (a demo never crosses shards)."""

    def __init__(s, d):
        info = json.loads((d / "info.json").read_text())
        s.parts = [(int(p[2]), int(p[3]), np.load(d / f"part_{k:03d}.npy", mmap_mode="r")) for k, p in enumerate(info["parts"])]
        s.shape = (s.parts[-1][1], *s.parts[0][2].shape[1:])

    def __getitem__(s, sl):
        a, b = sl.start, sl.stop
        for g0, g1, m in s.parts:
            if g0 <= a < g1:
                assert b <= g1, ("frame slice crosses shards", a, b, g0, g1)
                return m[a - g0:b - g0]
        raise IndexError(sl)


class Pairs:
    """Paired data for the feature canonicaliser (train --canon): perturbed frame -> clean frame of the same simulator state.
    Each root has meta/index.npz with an `aug` column; an augmented demo and the clean demo with the same (task_id, demo)
    are frame-aligned. The clean halves of several roots are loaded once (checked to be identical); roots without a clean
    half (augmented-only) must come after a complete root. Features are normalised with the given WM norm (fp16, resident).
    p_id: fraction of identity pairs in a batch (the input is the clean frame itself)."""

    def __init__(s, roots, norm, dev, encoder="dinov3_vits16", p_id=0.2):
        s.device, s.p_id, s.mu, s.sd = dev, p_id, norm["mu"].to(dev), norm["sd"].to(dev)
        chunks, s.clean, o, tasks0 = [], {}, 0, None
        lazy = bool(os.environ.get("SWIFTWAM_PAIRS_LAZY"))
        load = (lambda v: v) if lazy else np.array
        cols = {k: [] for k in ("io", "ic", "sp")}
        for r in map(Path, roots):
            ix, tasks = np.load(r / "meta/index.npz"), json.loads((r / "meta/tasks.json").read_text())
            assert tasks0 is None or tasks == tasks0, f"tasks.json of {r} differs from {roots[0]}"
            fp_ = r / f"feats/{encoder}/feats.npy"
            tasks0, f = tasks, (np.load(fp_, mmap_mode="r") if fp_.exists() else _Parts(r / f"feats/{encoder}"))
            st, ln, aug = ix["demo_start"], ix["demo_len"], ix["aug"]
            ref = {(int(t), int(d)): j for j, (t, d) in enumerate(zip(ix["task_id"], ix["demo"])) if not aug[j]}
            for j in np.nonzero(aug)[0]:
                key, l, sp = (int(ix["task_id"][j]), int(ix["demo"][j])), int(ln[j]), int(ix["split"][j])
                c = ref.get(key)
                assert c is not None or key in s.clean, f"{r} has no clean demo {key}: augmented-only roots must come after a complete root"
                assert c is None or (ln[c] == l and ix["split"][c] == sp), (r, key)
                x = None if c is None else f[st[c]:st[c] + l]
                if key not in s.clean:
                    s.clean[key] = (o, l, sp, len(chunks))
                    chunks.append(load(x))
                    o += l
                elif c is not None:
                    ch = chunks[s.clean[key][3]]
                    assert np.array_equal(x[[0, l - 1]], ch[[0, l - 1]]), f"clean demo {key} of {r} differs from an earlier root"
                c0 = s.clean[key][0]
                chunks.append(load(f[st[j]:st[j] + l]))
                for n_, v in (("io", np.arange(o, o + l)), ("ic", np.arange(c0, c0 + l)), ("sp", np.full(l, sp))):
                    cols[n_].append(v)
                o += l
        fdev = torch.device("cpu") if os.environ.get("SWIFTWAM_FEATS_CPU") else dev
        F = torch.empty((o, *chunks[0].shape[1:]), dtype=torch.float16, device=fdev)
        p = 0
        for k, ch in enumerate(chunks):
            F[p:p + len(ch)] = torch.from_numpy(np.array(ch) if lazy else ch).to(fdev)
            p += len(ch)
            chunks[k] = None
        for i in range(0, len(F), 4096):
            F[i:i + 4096] = ((F[i:i + 4096].to(dev).float() - s.mu) / s.sd).to(F.dtype).to(fdev)
        s.f = F
        for k, v in cols.items():
            setattr(s, k, torch.from_numpy(np.concatenate(v)).to(dev))
        s.anchors = {sp: torch.nonzero(s.sp == sp).squeeze(1) for sp in (0, 1)}  # positions of perturbed frames in io / ic
        s.temb = torch.zeros(1, 1, 1, device=dev)  # no language: one null token
        if torch.device(dev).type == "cuda":
            torch.cuda.empty_cache()

    @property
    def norm(s):
        return {"mu": s.mu.cpu(), "sd": s.sd.cpu()}

    def batch(s, B, split=0):  # -> (z_obs, z_can), each (B, T, D)
        a = s.anchors[split]
        i = a[torch.randint(len(a), (B,), device=s.device)]
        o, c = s.io[i], s.ic[i]
        return s.get(torch.where(torch.rand(B, device=s.device) < s.p_id, c, o)), s.get(c)

    def get(s, ix):  # frame indices -> features; host-memory features (SWIFTWAM_FEATS_CPU=1) go through a pinned buffer per thread
        if s.f.device == ix.device:
            return s.f[ix]
        import threading
        r, k = ix.reshape(-1).cpu(), threading.get_ident()
        if not hasattr(s, "_bufs"):
            s._bufs = {}
        if k not in s._bufs or s._bufs[k].shape[0] != len(r):
            s._bufs[k] = torch.empty((len(r), *s.f.shape[1:]), dtype=s.f.dtype).pin_memory()
        torch.index_select(s.f, 0, r, out=s._bufs[k])
        return s._bufs[k].to(ix.device).view(*ix.shape, *s.f.shape[1:])
