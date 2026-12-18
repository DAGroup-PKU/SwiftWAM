"""Wrist Flow-IDM: the language-blind action decoder of SwiftWAM.

Input (per decision step t, all features normalized):
  * main-camera frames z_{t-ih..t} (observed) and the near-term visual plan z_{t+1..t+H} (WM prediction at test time,
    ground-truth future features during training), concatenated per patch along channels -> one token per patch;
  * optional wrist-camera frames w_{t-n+1..t} (--wrist n, observed only; --wkeys picks one or more wrist streams
    feats/<encoder>_<key>, e.g. wl,wr for RoboTwin, concatenated along tokens; normalization statistics are stored in the
    checkpoint as `wnorm`);
  * optional proprioception (--proprio k1,k2 from meta/states/<k>.npy) over the same frames as the main-camera history:
    current value + frame-to-frame differences -> one extra token (per-dim mu / sd are buffers of the network).
Output: an action chunk of 2H low-level actions (two environment steps per visual frame).  7-D actions (LIBERO:
6-D continuous + gripper) use per-dim standardized continuous values and a gripper sign; other action sizes
(RoboTwin: 14-D joint targets) are fully continuous and standardized per dim.

Architecture: patch tokens -> `depth` pre-norm Transformer encoder layers -> per-layer cross-attention KV;
action expert = `depth` AdaLN(tau) blocks (same Block as the WM) over 2H noisy action tokens, trained with linear flow
matching (fm.loss, "abs" target) and sampled with `fsteps` Euler steps from Gaussian noise (fm.sample).

  python -m swiftwam.idm --wm <wm.pt> --h5 <h5_root> --H 8 --ih 3 --d 512 --depth 4 \\
      --wrist 1 --proprio robot0_eef_pos,robot0_gripper_qpos --steps 48000 --bal 0.5 --out runs/idm/idm_s0.pt
"""
import argparse
import json
import math
import os
import time
from argparse import Namespace
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn

from . import fm
from .model import Block, modulate, tsin
from .train import load_data

STRIDE = 2  # render stride: one visual frame = two environment steps
SAMPLERS = {"scratch1": dict(steps=1), "scratch2": dict(steps=2), "scratch3": dict(steps=3),  # WM sampler presets (kwargs of fm.sample)
            "scratch4": dict(steps=4), "scratch10": dict(steps=10)}


def pfeat(zp):  # proprioception history (B, nf, dp) raw values -> current value + frame differences (B, nf * dp)
    return torch.cat([zp[:, -1], torch.diff(zp, dim=1).flatten(1)], 1)


class Net(nn.Module):
    def __init__(s, D, T, n_in, n_act, d=256, depth=2, heads=4, n_w=0, n_p=0, T_w=0, ad=7):
        """D, T: feature dim / tokens per frame; n_in: main-camera frames (history + plan); n_act: actions per chunk;
        n_w: wrist frames (T_w tokens each, 0 = T); n_p: proprioception feature dim (pfeat); ad: action dim."""
        super().__init__()
        s.n_act, s.steps, s.ad = n_act, 10, ad
        s.inp, s.pos = nn.Linear(n_in * D, d), nn.Parameter(torch.randn(1, T, d) * 0.02)
        if n_w:
            s.win, s.wpos = nn.Linear(n_w * D, d), nn.Parameter(torch.randn(1, T_w or T, d) * 0.02)
        if n_p:
            s.pin, s.ppos = nn.Linear(n_p, d), nn.Parameter(torch.randn(1, 1, d) * 0.02)
            s.register_buffer("pmu", torch.zeros(n_p)), s.register_buffer("psd", torch.ones(n_p))
        s.blocks = nn.ModuleList(nn.TransformerEncoderLayer(d, heads, 4 * d, 0.0, "gelu", batch_first=True, norm_first=True)
                                 for _ in range(depth))
        # action expert: same Block as the WM target stream (AdaLN(tau) self-attention + cross-attention + MLP)
        s.hn0, s.ain, s.apos = nn.LayerNorm(d), nn.Linear(ad, d), nn.Parameter(torch.randn(1, n_act, d) * 0.02)
        s.temb = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        s.fblocks = nn.ModuleList(Block(d, heads) for _ in range(depth))
        s.hn, s.hada, s.head = nn.LayerNorm(d, elementwise_affine=False), nn.Linear(d, 2 * d), nn.Linear(d, ad)
        for m in [*(b.ada for b in s.fblocks), s.hada, s.head]:
            nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)

    def forward(s, zs, zw=None, zp=None, y=None):
        """zs (B, n_in, T, D) main-camera frames; zw (B, n_w, T_w, D) wrist frames; zp (B, nf, dp) raw proprioception.
        y (B, n_act, ad): standardized action chunk -> returns the flow-matching loss; otherwise samples a chunk (B, n_act, ad)
        with `s.steps` Euler steps. The IDM is language-blind."""
        h = s.inp(zs.transpose(1, 2).flatten(2).to(s.inp.weight.dtype)) + s.pos
        if hasattr(s, "win"):
            h = torch.cat([h, s.win(zw.transpose(1, 2).flatten(2).to(s.win.weight.dtype)) + s.wpos], 1)
        if hasattr(s, "pin"):
            p = (pfeat(zp.float()) - s.pmu) / s.psd
            h = torch.cat([h, (s.pin(p.to(s.pin.weight.dtype))[:, None] + s.ppos).to(h.dtype)], 1)
        for b in s.blocks:
            h = b(h)
        kv = [b.ca.kvs(s.hn0(h)) for b in s.fblocks]
        if y is not None:
            return fm.loss(s.vel, kv, y, "abs")
        return fm.sample(s.vel, kv, h.new_zeros(len(h), s.n_act, s.ad, dtype=torch.float), "abs", steps=s.steps)[0]

    def vel(s, x, t, kv):
        """Velocity field: x (B, n_act, ad) noisy chunk, t (B,) noise level -> (B, n_act, ad)."""
        g = s.ain(x.to(s.ain.weight.dtype)) + s.apos
        c = s.temb(tsin(t).to(g.dtype))
        for b, k in zip(s.fblocks, kv):
            g = b(g, c, k)
        sh, sc = s.hada(c).chunk(2, -1)
        return s.head(modulate(s.hn(g), sh, sc))


def offsets(a):  # main-camera input frames relative to t (WM steps): history t-ih..t, then the plan t+1..t+H
    return torch.arange(-a.ih, a.H + 1)


def poffs(a):  # proprioception frames relative to t: same as the image history
    return torch.arange(-a.ih, 1)


def woffs(a):  # wrist frames relative to t: t-n+1..t
    return torch.arange(1 - a.wrist, 1)


def new_net(a, dims, n_act):
    D, T, _ = dims
    net = Net(D, T, len(offsets(a)), n_act, d=a.d, depth=a.depth, n_w=len(woffs(a)) if a.wrist else 0,
              T_w=getattr(a, "wT", 0), n_p=a.pdim * len(poffs(a)), ad=getattr(a, "adim", 7))
    net.steps = a.fsteps
    return net


def make(ck, dev):
    """IDM checkpoint dict -> (eval-mode Net on dev, args Namespace, action statistics {mu, sd} on dev)."""
    a = Namespace(**ck["args"])
    net = new_net(a, ck["dims"], ck["n_act"])
    net.load_state_dict(ck["model"])
    return net.to(dev).eval(), a, {k: v.to(dev) for k, v in ck["astats"].items()}


def cont(st, d):  # d-D actions: 7-D with 6-D statistics = 6-D continuous + gripper; any other size is fully continuous (RoboTwin joints)
    return not (d == 7 and st["mu"].shape[-1] == 6)


def decode(out, st):  # -> raw action units; gripper +-1 (fully continuous: per-dim de-standardization)
    if cont(st, out.shape[-1]):
        return out.float() * st["sd"] + st["mu"]
    return torch.cat([out[..., :6].float() * st["sd"] + st["mu"], torch.where(out[..., 6:] > 0, 1.0, -1.0)], -1)


def clip(y, st):  # inference: OSC actions are clipped to [-1, 1]; joint targets (fully continuous) are not
    return y if cont(st, y.shape[-1]) else y.clamp(-1, 1)


def ytgt(act, st):  # flow target: standardized continuous dims + gripper +-1 (fully continuous: per-dim standardization)
    if cont(st, act.shape[-1]):
        return (act - st["mu"]) / st["sd"]
    return torch.cat([(act[..., :6] - st["mu"]) / st["sd"], torch.where(act[..., 6:] > 0, 1.0, -1.0)], -1)


@torch.no_grad()
def metrics(out, act, st):
    p = decode(out, st)
    if cont(st, act.shape[-1]):
        e = (p - act) ** 2
        return {"mse": e.mean().item(), "nmse": (e / st["sd"] ** 2).mean().item(), "grip": float("nan")}
    e, g = (p[..., :6] - act[..., :6]) ** 2, (p[..., 6:] - torch.where(act[..., 6:] > 0, 1.0, -1.0)) ** 2
    return {"mse": e.mean().item(), "nmse": (e / st["sd"] ** 2).mean().item(), "grip": ((p[..., 6] > 0) == (act[..., 6] > 0)).float().mean().item()}


def load_actions(data, wa, h5root, n):
    """-> (N, n, adim): frame f (k-th frame of its demo) gets a_{2k..2k+n-1} from <h5root>/<suite>/<task>_demo.hdf5;
    past the demo end the last action is repeated (only on frames that are never trained on)."""
    root = Path(wa.data)
    tasks = json.loads((root / "meta/tasks.json").read_text())
    ix = np.load(root / "meta/index.npz")
    suites, out, fs = wa.suites.split(",") if wa.suites else None, [], {}
    for t, d, l in zip(ix["task_id"], ix["demo"], ix["demo_len"]):
        s = tasks[t]["suite"]
        if suites and s not in suites:
            continue
        p = Path(h5root) / s / f"{tasks[t]['task']}_demo.hdf5"
        if p not in fs:
            fs[p] = h5py.File(p, "r")
        a = fs[p][f"data/demo_{d}/actions"][()]
        assert l == math.ceil(len(a) / STRIDE), (str(p), d, l, len(a))
        out.append(a[np.minimum(STRIDE * np.arange(l)[:, None] + np.arange(n), len(a) - 1)])
    A = np.concatenate(out).astype(np.float32)
    err = np.abs(A[:, 0] - np.load(root / "meta/actions.npy")[data.src]).max()
    assert err < 1e-5, f"hdf5 actions do not match meta/actions.npy (max err {err})"
    return torch.from_numpy(A).to(data.device)


def frames(data, split, H, hist):  # frames with H future frames inside the demo; hist: also a full K-frame history
    f = torch.nonzero(data.fsplit == split).squeeze(1)
    f = f[f + H * data.delta < data.fend[f]]
    return f[f - (data.K - 1) * data.delta >= data.fstart[f]] if hist else f


def zin(data, f, offs, F=None):
    """Frames f + offs (WM steps) -> features; history before the demo start repeats the first frame (as at inference),
    frames past the demo end take the last frame.  F: another store in the same frame order (wrist / proprioception)."""
    ix = torch.maximum(f[:, None] + offs.to(f.device) * data.delta, data.fstart[f][:, None])
    ix = torch.minimum(ix, data.fend[f][:, None] - 1)
    if F is not None:
        if hasattr(F, "to_dev"):  # memory-mapped multi-view store (data.CatViews)
            return F.to_dev(ix.cpu(), ix.device)
        return F[ix] if F.device == ix.device else F[ix.cpu()].to(ix.device, non_blocking=True)
    return data.get(ix) if hasattr(data, "get") else data.f[ix]


def load_wrist(data, wa, norm=None, keys="wrist"):
    """Extra camera streams feats/<encoder>_<key> (same global frame order as the main camera).  Comma-separated keys are
    concatenated along tokens with per-view per-channel mu / sd (then (T, D)); without `norm`, statistics come from 20000
    training frames drawn with a fixed seed.  Resident on the GPU; SWIFTWAM_FEATS_CPU=1 keeps it in host memory;
    SWIFTWAM_FEATS_MMAP=1 reads sharded local stores (info.json "parts") on demand.  -> (W, wnorm)"""
    from .data import CatViews, MmapParts, load_parts
    dev, ks = data.device, keys.split(",")
    fds = [Path(wa.data) / f"feats/{wa.encoder}_{k}" for k in ks]
    infs = [json.loads((fd / "info.json").read_text()) if (fd / "info.json").exists() else {} for fd in fds]
    ident = len(data.src) == len(data.f) and (np.asarray(data.src) == np.arange(len(data.src))).all()
    tr = torch.nonzero(data.fsplit == 0).squeeze(1)
    pick = tr[torch.randperm(len(tr), device=dev, generator=torch.Generator(device=dev).manual_seed(0))[:20000]]
    stat = lambda x: (x.mean(0), x.std(0).clamp_min(1e-6))  # x: (n, T, D) -> per channel
    if os.environ.get("SWIFTWAM_FEATS_MMAP") and ident and all("parts" in i for i in infs):
        W = CatViews([MmapParts(fd, i, len(data.src)) for fd, i in zip(fds, infs)])
        if norm is None:
            x = W.raw(pick.cpu(), dev).float()
            T1 = x.shape[1] // len(ks)
            ms = [stat(x[:, v * T1:(v + 1) * T1].flatten(0, 1)) for v in range(len(ks))]
            norm = {"mu": ms[0][0].cpu(), "sd": ms[0][1].cpu()} if len(ks) == 1 else \
                {"mu": torch.stack([m[0] for m in ms]).repeat_interleave(T1, 0).cpu(), "sd": torch.stack([m[1] for m in ms]).repeat_interleave(T1, 0).cpu()}
            del x
        W.mu, W.sd = norm["mu"].to(dev), norm["sd"].to(dev)
        return W, norm
    wdev = "cpu" if os.environ.get("SWIFTWAM_FEATS_CPU") else dev
    Ws, mus, sds = [], [], []
    for v, (fd, inf) in enumerate(zip(fds, infs)):
        W = None
        if "parts" in inf:  # sharded store: read whole (global frame order)
            f = load_parts(fd, inf, inf["parts"][-1][3])
            if wdev == "cpu" and ident:
                W = f
            else:
                f = f.numpy()
        else:
            f = np.load(fd / "feats.npy", mmap_mode="r")
        if W is None:
            W = torch.empty((len(data.src), *f.shape[1:]), dtype=torch.float16, device=wdev)
            for a, l in zip(data.start.tolist(), data.length.tolist()):  # copy demo by demo (data.src is contiguous inside a demo)
                W[a:a + l] = torch.from_numpy(np.array(f[data.src[a]:data.src[a] + l])).to(wdev)
        if norm is None:
            m = stat(W[pick.to(W.device)].to(dev).float().flatten(0, 1))
        else:  # given norm: (D,) for one view, (T, D) for several (take this view's rows)
            T1 = W.shape[1]
            m = (norm["mu"], norm["sd"]) if len(ks) == 1 else (norm["mu"][v * T1:(v + 1) * T1], norm["sd"][v * T1:(v + 1) * T1])
            m = (m[0].to(dev), m[1].to(dev))
        for i in range(0, len(W), 4096):
            W[i:i + 4096] = ((W[i:i + 4096].to(dev).float() - m[0]) / m[1]).to(W.dtype).to(W.device)
        Ws.append(W), mus.append(m[0].expand(W.shape[1], -1) if len(ks) > 1 and m[0].dim() == 1 else m[0]), sds.append(m[1].expand(W.shape[1], -1) if len(ks) > 1 and m[1].dim() == 1 else m[1])
    if norm is None:
        norm = {"mu": mus[0].cpu(), "sd": sds[0].cpu()} if len(ks) == 1 else {"mu": torch.cat(mus).cpu(), "sd": torch.cat(sds).cpu()}
    torch.cuda.empty_cache()
    return (Ws[0] if len(Ws) == 1 else torch.cat(Ws, 1)), norm


def load_prop(data, keys):  # comma-separated state keys -> (N, dp) raw values in data frame order
    return torch.cat([data.state(k) for k in keys.split(",")], 1)


def setup(wm_path, h5, H, dev, suites=None, root=""):
    """--wm: the WM checkpoint that fixes the data root, encoder and normalization.
    suites: load only these suites (norm still from the WM); root: another data root (norm still from the WM)."""
    ck = torch.load(wm_path, map_location="cpu")
    wa = Namespace(**ck["args"])
    wa.suites = wa.suites if suites is None else suites
    wa.data = root or wa.data
    data = load_data(wa, dev, ck["norm"])
    return ck, wa, data, load_actions(data, wa, h5, STRIDE * wa.delta * H)


def train(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    ck, wa, data, A = setup(a.wm, a.h5, a.H, dev, a.suites or None, a.data)
    tr, va = frames(data, 0, a.H, False), frames(data, 1, a.H, True)
    if a.trainval:  # val demos are trained on as well (val is only monitored)
        tr = torch.cat([tr, frames(data, 1, a.H, False)])
    a.adim = A.shape[-1]  # 7 (6-D OSC + gripper) or fully continuous (RoboTwin 14-D joint targets)
    nc = 6 if a.adim == 7 else a.adim
    st = {"mu": A[tr, :, :nc].reshape(-1, nc).mean(0), "sd": A[tr, :, :nc].reshape(-1, nc).std(0).clamp_min(1e-4)}
    n_act, offs = A.shape[1], offsets(a)
    zi = lambda f: zin(data, f, offs)
    assert a.wrist <= a.ih + 1, "--wrist cannot exceed the main-camera history + current frame"
    if a.cam_drop:
        assert a.wrist > 0 and len(a.cam_drop.split(",")) == 2 and sum(float(x) for x in a.cam_drop.split(",")) <= 1, \
            "--cam_drop needs --wrist and ph + pw <= 1"
    W, wn = load_wrist(data, wa, keys=a.wkeys or "wrist") if a.wrist else (None, None)
    a.wT = W.shape[1] if a.wrist else 0  # wrist tokens per frame
    zw = (lambda f: zin(data, f, woffs(a), W)) if a.wrist else (lambda f: None)
    P = load_prop(data, a.proprio) if a.proprio else None
    a.pdim = P.shape[1] if a.proprio else 0
    zp = (lambda f: zin(data, f, poffs(a), P)) if a.proprio else (lambda f: None)
    net = new_net(a, ck["dims"], n_act).to(dev)
    if a.proprio:  # per-dim statistics over the training frames (history before the demo start repeats the first frame)
        x = pfeat(zp(tr))
        net.pmu.copy_(x.mean(0)), net.psd.copy_(x.std(0).clamp_min(1e-4))
        print(f"proprio {a.proprio}: {a.pdim} dims x {len(poffs(a))} frames, sd {net.psd.cpu().numpy().round(4)}", flush=True)
    pars = list(net.parameters())
    opt = torch.optim.AdamW(pars, lr=a.lr, weight_decay=a.wd, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(i / a.steps, 1.0))))
    amp = lambda: torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda")
    print(f"idm: params {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M  train {len(tr)}  val {len(va)}  n_act {n_act}", flush=True)
    bal = None
    if a.bal >= 0:  # balanced sampling over suites / tasks / data groups (same as train --bal)
        from .data import bal_sampler
        bal = bal_sampler(data, tr, a.bal, wa.suites.split(",") if wa.suites else None)

    def draw():  # training frames and their main-camera inputs
        f = bal(a.bs) if bal is not None else tr[torch.randint(len(tr), (a.bs,), device=dev)]
        return f, zi(f)
    nb = draw
    if a.prefetch:  # a background thread fetches the next batch (same CUDA stream; disk reads release the GIL)
        from concurrent.futures import ThreadPoolExecutor
        pf = ThreadPoolExecutor(1)
        fut = [pf.submit(draw)]

        def prefetched():
            b = fut[0].result()
            fut[0] = pf.submit(draw)
            return b
        nb = prefetched
    assert a.accum >= 1 and a.bs % a.accum == 0, "--bs must be divisible by --accum"
    t0, i0, rp = time.time(), 0, Path(str(a.out) + ".resume")
    if a.save_every and rp.exists():  # rerunning the same command resumes from the latest resume point
        r = torch.load(rp, map_location="cpu")
        net.load_state_dict(r["model"]), opt.load_state_dict(r["opt"]), sched.load_state_dict(r["sched"])
        i0 = r["step"] + 1
        print(f"resuming from step {r['step']} ({rp})", flush=True)
    for i in range(i0, a.steps + 1):
        f, z = nb()
        w = zw(f)
        if a.cam_drop:  # two-way camera dropout, mutually exclusive: u < ph drops the observed main-camera frames (not the plan),
            ph_, pw_ = (float(x) for x in a.cam_drop.split(","))  # ph <= u < ph + pw drops the wrist input
            u_ = torch.rand(len(z), device=dev)
            z = torch.where((u_ < ph_)[:, None, None, None] & (torch.arange(z.shape[1], device=dev) <= a.ih)[None, :, None, None], torch.zeros_like(z), z)
            w = torch.where(((u_ >= ph_) & (u_ < ph_ + pw_))[:, None, None, None], torch.zeros_like(w), w)
        if a.accum > 1:  # micro-batches (memory only): input noise drawn for the whole batch first
            mb_ = a.bs // a.accum
            zn_, wn_, p_, y_ = z + a.noise * torch.randn_like(z), None if w is None else w + a.noise * torch.randn_like(w), zp(f), ytgt(A[f], st)
            opt.zero_grad(set_to_none=True)
            l = 0.0
            for j in range(0, a.bs, mb_):
                with amp():
                    l_ = net(zn_[j:j + mb_], zw=None if wn_ is None else wn_[j:j + mb_], zp=None if p_ is None else p_[j:j + mb_], y=y_[j:j + mb_]) / a.accum
                l_.backward()
                l = l + l_.detach()
        else:
            with amp():
                l = net(z + a.noise * torch.randn_like(z), zw=w if w is None else w + a.noise * torch.randn_like(w), zp=zp(f), y=ytgt(A[f], st))
            opt.zero_grad(set_to_none=True)
            l.backward()
        torch.nn.utils.clip_grad_norm_(pars, 1.0)
        opt.step(), sched.step()
        if a.save_every and i > 0 and i % a.save_every == 0:
            torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": i}, rp)
        if i % a.log == 0 or i == a.steps:
            net.eval()
            with torch.no_grad(), amp():  # validation in chunks of 1024 frames
                out = torch.cat([net(zi(va[j:j + 1024]), zw=zw(va[j:j + 1024]), zp=zp(va[j:j + 1024])) for j in range(0, len(va), 1024)])
            m, m2 = metrics(out, A[va], st), metrics(out[:, :2], A[va, :2], st)
            net.train()
            print(f"{i:>6} loss {l.item():.4f}  val nmse {m['nmse']:.4f} (first 2: {m2['nmse']:.4f}) mse {m['mse']:.5f} grip {m['grip']:.3f}  "
                  f"{(time.time() - t0) / max(i - i0, 1) * 1e3:.0f}ms/it", flush=True)
    if rp.exists():  # finished: the resume point is no longer needed
        rp.unlink()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": net.state_dict(), "args": vars(a), "dims": ck["dims"], "K": wa.K, "n_act": n_act,
                "astats": {k: v.cpu() for k, v in st.items()}, "wnorm": wn}, a.out)


def get_args(argv=None):
    p = argparse.ArgumentParser(description="Train the wrist Flow-IDM on frozen features.")
    a = p.add_argument
    a("--wm", required=True, help="WM checkpoint: data root, encoder and normalization")
    a("--h5", required=True, help="action HDF5 root: <h5>/<suite>/<task>_demo.hdf5 with data/demo_<k>/actions")
    a("--data", default="", help="another data root with the same layout (norm / encoder still from --wm)")
    a("--suites", default="", help="comma-separated suites to train on (default: those of --wm)")
    a("--H", type=int, default=1, help="plan frames; the action chunk has 2H actions")
    a("--ih", type=int, default=3, help="main-camera history frames before t (<= K - 1)")
    a("--d", type=int, default=256); a("--depth", type=int, default=2)
    a("--steps", type=int, default=2000); a("--bs", type=int, default=256); a("--lr", type=float, default=5e-4)
    a("--wd", type=float, default=0.05); a("--accum", type=int, default=1, help="gradient-accumulation micro-batches (global --bs unchanged)")
    a("--noise", type=float, default=0.1, help="Gaussian noise added to the input features (normalized space)")
    a("--log", type=int, default=500); a("--seed", type=int, default=0)
    a("--out", required=True)
    a("--wrist", type=int, default=0, help=">0: also read the last n real wrist frames t-n+1..t (<= ih + 1)")
    a("--wkeys", default="wrist", help="wrist streams feats/<encoder>_<key>; comma-separated keys are concatenated (e.g. wl,wr)")
    a("--cam_drop", default="", help="training: 'ph,pw' two-way camera dropout (u < ph drops the observed main-camera frames, "
                                     "ph <= u < ph + pw drops the wrist input); empty = off")
    a("--proprio", default="", help="comma-separated proprioception keys (meta/states/<key>.npy)")
    a("--fsteps", type=int, default=10, help="Euler steps of the flow head at inference")
    a("--trainval", action="store_true", help="also train on the val demos (val is still reported)")
    a("--bal", type=float, default=-1.0, help=">=0: balanced sampling (data.bal_sampler): suites equal, tasks uniform, clean frames this share")
    a("--save_every", type=int, default=0, help="write a resume point <out>.resume every n steps; rerun the same command to resume")
    a("--prefetch", action="store_true", help="fetch the next batch in a background thread")
    return p.parse_args(argv)


def main():
    e = get_args()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    train(e)


if __name__ == "__main__":
    main()
