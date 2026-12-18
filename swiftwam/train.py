"""Train the SwiftWAM world model (rolling multi-horizon flow matching) or the --canon feature canonicaliser.

  python -m swiftwam.train --data <root> --encoder <lib> --text <table> --tgt_offs 1,2,3,4,5,6,7,8,16,24,32 --n_fut 11 \\
      --roll 0.5 --roll_sort --hw 0.5 --far_clamp 8 --alpha 13 --txt_noise 0.3 --out runs/wm
  torchrun --nproc_per_node <n> -m swiftwam.train ...   (DDP; --bs is per GPU, global batch = bs * accum * n)

Checkpoint: <out>/ckpt.pt = {"model": EMA weights, "args": vars(args), "norm": feature norm, "dims": (D, T, Dt)}.
Rebuild a model with `build(ckpt["args"], ckpt["dims"])`.
"""
import argparse
import contextlib
import copy
import json
import math
import os
import time
from argparse import Namespace
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from . import fm
from .data import Feats, Pairs, bal_sampler
from .model import WM


def get_args(argv=None):
    p = argparse.ArgumentParser(description="Train the SwiftWAM world model / feature canonicaliser on frozen features.")
    a = p.add_argument
    # data
    a("--data", default="data", help="data root (meta/, feats/, text/)")
    a("--encoder", default="dinov3_vits16", help="feature library <data>/feats/<encoder> (multi-view libraries list their views in info.json)")
    a("--text", default="flan-t5-base", help="text-embedding table <data>/text/<text>.pt")
    a("--suites", default="", help="comma-separated suites to use; empty string = all")
    a("--trainval", action="store_true", help="also train on the val demos (val loss is still reported, on seen data)")
    a("--norm_from", default="", help="take the feature norm from this file (a checkpoint or norm file with key 'norm') instead of recomputing it")
    a("--bal", type=float, default=-1.0, help=">=0: balanced multi-suite sampling (data.bal_sampler): equal share per suite, uniform tasks within a suite, "
                                              "this fraction of clean frames per task, the rest split between augmented / generated demos by frame count")
    a("--prefetch", action="store_true", help="prepare the next training batch in a background thread")
    # model
    a("--mode", default="abs", choices=["abs"], help="flow-matching target: absolute future features (the only mode implemented)")
    a("--K", type=int, default=4, help="history frames")
    a("--delta", type=int, default=1, help="frame stride of the history")
    a("--d", type=int, default=512); a("--depth", type=int, default=8); a("--heads", type=int, default=8)
    a("--ctx_depth", type=int, default=2, help="context-encoder blocks"); a("--head_w", type=int, default=1024, help="output-head width")
    a("--n_fut", type=int, default=1, help="number of target slots (= number of --tgt_offs)")
    a("--tgt_offs", default="", help="time offsets of the target slots, comma-separated (e.g. 1,2,3,4,5,6,7,8,16,24,32; required except with "
                                     "--canon). With --canon_slot the list starts with 0")
    a("--far_clamp", type=int, default=0, help="--tgt_offs: anchors only need this much future; targets past the demo end take its last frame; 0 = need all offsets")
    a("--tgt_tok", type=int, default=0, help=">0: multi-view library; only the first tgt_tok tokens of each frame (first view) are predicted, the rest are context only")
    a("--xin_zero", action="store_true", help="with --tgt_tok: separate zero-initialised input layer and zero position embedding for the context-only views")
    a("--xtok_last", action="store_true", help="with --tgt_tok: context-only views are taken from the current frame only")
    # flow matching
    a("--alpha", type=float, default=3.0, help="noise-level shift tau = u / (alpha - (alpha - 1) u)")
    a("--p_uni", type=float, default=0.3, help="probability of an unshifted (uniform) synchronous noise level")
    a("--p_drop", type=float, default=0.1, help="language dropout probability (classifier-free guidance)")
    a("--txt_noise", type=float, default=0.0, help="Gaussian noise added to the text embeddings during training (relative to each token's RMS)")
    a("--roll", type=float, default=0.0, help="probability of a rolling per-slot noise profile (near slots cleaner than far slots); the other samples use one level for all slots")
    a("--roll_sort", action="store_true", help="--roll profile = i.i.d. U(0,1) levels sorted in descending order (any monotone profile)")
    a("--hw", type=float, default=0.0, help="with --roll: per-slot loss weight proportional to (time offset)^hw, normalised to mean 1; 0 = uniform")
    a("--lw_motion", type=float, default=0.0, help="per-patch loss weight 1 + lw_motion * (change of the patch from the current frame / mean change, clipped at 5), normalised to mean 1")
    a("--lw_slot", action="store_true", help="with --lw_motion: normalise the change and the weights within every target slot (redistributes only within a frame)")
    a("--cam_drop", default="", help="'ph,pw' with --tgt_tok: per training sample u ~ U(0,1); u < ph zeroes the main-view tokens of the K context frames, "
                                     "ph <= u < ph+pw zeroes the context-only (wrist) tokens (mutually exclusive); empty = off")
    a("--canon_slot", action="store_true", help="built-in canonicalisation: --tgt_offs starts with 0; the context stays the (augmented) observation, "
                                                "every target slot (incl. t+0) is the clean frame of the same simulator state")
    # feature canonicaliser
    a("--canon", default="", help="comma-separated paired data roots: train the feature canonicaliser z_obs -> z_can (needs --K 1 --n_fut 1; no language)")
    a("--canon_norm", default="", help="--canon: file (checkpoint or norm file, key 'norm') with the WM feature norm to use")
    a("--canon_pid", type=float, default=0.2, help="--canon: fraction of identity pairs (input = clean frame)")
    # optimisation
    a("--bs", type=int, default=256, help="batch size per GPU"); a("--accum", type=int, default=1, help="gradient accumulation micro-batches per step")
    a("--lr", type=float, default=3e-4); a("--wd", type=float, default=0.01)
    a("--steps", type=int, default=50000); a("--warmup", type=int, default=1000); a("--ema", type=float, default=0.999)
    a("--compile", action="store_true"); a("--seed", type=int, default=0)
    a("--init", default="", help="initialise from this checkpoint (new parameters keep their initialisation; a source with other target "
                                 "slots needs --init_offs)")
    a("--init_offs", action="store_true", help="--init source is a --tgt_offs model: match target slots by time offset (nearest available offset; "
                                               "the t+0 slot takes the source's current-frame history slot)")
    # output
    a("--out", default="runs/dev"); a("--log", type=int, default=200); a("--save", type=int, default=5000)
    a("--keep", default="", help="comma-separated steps at which to also save <out>/ckpt_s<step>.pt")
    a("--resume_every", type=int, default=0, help=">0: save <out>/resume.pt every this many steps; rerunning the same command resumes")
    return p.parse_args(argv)


def ckpt_args(args):
    """Training args (dict, e.g. ckpt["args"], or Namespace) -> Namespace with every flag of this code (missing keys take the
    defaults; unknown keys are carried along and ignored). Only --mode abs is supported (ValueError otherwise)."""
    d = dict(vars(args) if isinstance(args, Namespace) else args)
    if d.get("mode", "abs") != "abs":
        raise ValueError(f"--mode {d['mode']} is not supported by this code")
    return Namespace(**{**vars(get_args([])), **d})


def build(a, dims):
    """Training args (Namespace or dict) + dims (D, T, Dt) = (feature dim, tokens per frame incl. context-only views, text dim) -> WM."""
    a = ckpt_args(a)
    D, T, Dt = dims
    n = a.tgt_tok or T  # predicted tokens per frame (first view); the rest are context-only views
    return WM(D, n, a.K, Dt, a.d, a.depth, a.heads, a.ctx_depth, a.head_w, a.n_fut, n_xtok=T - n, xin_zero=a.xin_zero, xtok_last=a.xtok_last)


def load_data(a, dev, norm=None):  # a: training args (also a checkpoint's args, e.g. when the IDM loads the WM's data)
    if getattr(a, "canon", ""):
        assert norm is not None or a.canon_norm, "--canon needs --canon_norm (file with the WM feature norm)"
        return Pairs(a.canon.split(","), norm or torch.load(a.canon_norm, map_location="cpu")["norm"], dev, a.encoder, p_id=a.canon_pid)
    return Feats.load(a.data, a.encoder, a.text, a.K, a.delta, dev, a.suites.split(",") if a.suites else None, norm)


def pair_clean(data, root, suites, dev):
    """--canon_slot: every frame -> the frame index (in data order) of the clean frame of the same simulator state; clean frames map
    to themselves. Index without an `aug` column: demo ids >= 1000 are augmented copies 1000 * v + d of the clean demo d of the
    same task. With an `aug` column: an augmented demo with the same (task, demo id) as a clean demo is its copy. Paired demos must
    have equal length."""
    import numpy as np
    root = Path(root)
    ix, tasks = np.load(root / "meta/index.npz"), json.loads((root / "meta/tasks.json").read_text())
    keep = np.isin([tasks[t]["suite"] for t in ix["task_id"]], suites.split(",")) if suites else np.ones(len(ix["demo"]), bool)  # same as Feats.load
    tid, dm = ix["task_id"][keep], ix["demo"][keep]
    has_aug = "aug" in ix.files
    aug = ix["aug"][keep] > 0 if has_aug else dm >= 1000
    st, ln = data.start.numpy(), data.length.numpy()
    row = {(int(t), int(d)): r for r, (t, d, g) in enumerate(zip(tid, dm, aug)) if not g}
    m, n = np.arange(int(ln.sum())), 0
    for r in np.nonzero(aug)[0]:
        c = row.get((int(tid[r]), int(dm[r]) if has_aug else int(dm[r]) % 1000))
        assert c is not None and ln[c] == ln[r], f"augmented demo {(int(tid[r]), int(dm[r]))} has no clean demo of equal length"
        m[st[r]:st[r] + ln[r]] = np.arange(st[c], st[c] + ln[c])
        n += 1
    print(f"canon_slot: targets of {n} augmented demos replaced by their clean frames ({len(row)} clean demos)", flush=True)
    return torch.from_numpy(m).to(dev)


class Step(torch.nn.Module):  # context + denoiser forward + loss in one module (for DDP / torch.compile)
    def __init__(s, wm, a):
        super().__init__()
        s.wm, s.a, s.sw = wm, a, None
        if a.hw and a.roll > 0:  # per-slot weights proportional to the time offset^hw (the t+0 slot of --canon_slot counts as offset 1), mean 1
            k = torch.tensor([max(float(x), 1.0) if a.canon_slot else float(x) for x in a.tgt_offs.split(",")]) ** a.hw
            s.sw = k / k.mean()

    def forward(s, ctx, txt, tmask, drop, x1, pw=None):
        a = s.a
        sw = None if s.sw is None else s.sw.to(x1.device)
        kv = s.wm.context(ctx, txt, tmask, drop)
        return fm.loss(s.wm, kv, x1, a.mode, a.alpha, a.p_uni, pw=pw, slots=a.n_fut if a.roll > 0 else 0,
                       roll=a.roll, roll_sort=a.roll_sort, sw=sw)


def main(argv=None):
    a = get_args(argv)
    assert not a.hw or a.roll > 0, "--hw (per-slot loss weights) needs --roll"
    assert not a.canon or (a.K == 1 and a.n_fut == 1 and not (a.tgt_offs or a.bal >= 0 or a.canon_slot or a.tgt_tok or a.roll)), \
        "--canon trains a single-frame canonicaliser: --K 1 --n_fut 1, without --tgt_offs / --bal / --canon_slot / --tgt_tok / --roll"
    assert a.canon or (a.tgt_offs and len(a.tgt_offs.split(",")) == a.n_fut), "the world model needs --tgt_offs with --n_fut offsets"
    assert not a.cam_drop or (a.tgt_tok and len(a.cam_drop.split(",")) == 2 and sum(float(x) for x in a.cam_drop.split(",")) <= 1), \
        "--cam_drop 'ph,pw' needs --tgt_tok and ph + pw <= 1"
    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    rank = dist.get_rank() if ddp else 0
    dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    torch.manual_seed(a.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    data = load_data(a, dev, torch.load(a.norm_from, map_location="cpu")["norm"] if a.norm_from else None)
    if a.trainval:
        data.anchors[0] = torch.cat([data.anchors[0], data.anchors[1]])
    dims = (data.f.shape[2], data.f.shape[1], data.temb.shape[-1])
    snorm = data.norm
    toffs = torch.tensor([int(x) for x in a.tgt_offs.split(",")], device=dev) if a.tgt_offs else None
    Hf = min(int(toffs.max()), a.far_clamp or 10 ** 6) if toffs is not None else None  # future span an anchor needs (not --canon)
    bal = None
    if a.bal >= 0:
        assert not a.canon, "--bal does not work with --canon"
        bal = bal_sampler(data, data.anchors_h(0, Hf), a.bal, a.suites.split(",") if a.suites else None)
    cmap = None
    if a.canon_slot:  # context = the (augmented) observation, every target slot (incl. t+0) = clean frame of the same state
        assert toffs is not None and int(toffs[0]) == 0, "--canon_slot needs --tgt_offs starting with 0"
        cmap = pair_clean(data, a.data, a.suites, dev)
    wm = build(a, dims).to(dev)
    if a.init:
        ck = torch.load(a.init, map_location="cpu")
        sd = ck["model"]
        if sd["fpos"].shape != wm.fpos.shape:  # different target slots: every target slot takes the source slot of the nearest time offset
            assert a.init_offs, "--init source has other target slots: add --init_offs"
            offs, fp0 = [int(x) for x in a.tgt_offs.split(",")], sd["fpos"]
            so = list(range(-(a.K - 1), 1)) + [int(x) for x in ck["args"]["tgt_offs"].split(",")]  # [history -(K-1)..0, source tgt_offs]
            assert len(so) == fp0.shape[1], "--init_offs: the source must be a --tgt_offs model"
            jm = [min(range(len(so)), key=lambda j: abs(so[j] - k)) for k in offs]
            sd["fpos"] = fp0[:, list(range(a.K)) + jm]
            print(f"init_offs: target offsets {offs} <- source time slots {[so[j] for j in jm]}", flush=True)
        miss = wm.load_state_dict(sd, strict=False)
        print("init from", a.init, "missing:", miss.missing_keys, flush=True)
    ema = copy.deepcopy(wm).requires_grad_(False)
    net = Step(wm, a)
    net = DDP(net, device_ids=[dev.index]) if ddp else net
    net = torch.compile(net) if a.compile else net
    opt = torch.optim.AdamW(wm.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=a.wd, fused=dev.type == "cuda")
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(i / a.steps, 1.0))))
    amp = (lambda: torch.autocast("cuda", torch.bfloat16)) if dev.type == "cuda" else contextlib.nullcontext
    out = Path(a.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        (out / "args.json").write_text(json.dumps(vars(a), indent=1))
        print(f"params {sum(p.numel() for p in wm.parameters()) / 1e6:.1f}M  frames {len(data.f)}  "
              f"anchors {len(data.anchors[0])}/{len(data.anchors[1])}", flush=True)

    def tx(task, split):  # text embeddings (random paraphrase row and relative Gaussian noise during training)
        txt, tm = data.text(task, rand=split == 0)
        if split == 0 and a.txt_noise > 0:
            txt = txt.float()
            txt = txt + a.txt_noise * txt.pow(2).mean(-1, keepdim=True).sqrt() * torch.randn_like(txt) * tm[..., None]
        return txt, tm

    def xb(split):  # -> (context (B, K, T, D), text (B, L, Dt), text mask (B, L), targets (B, n_fut * n_tok, D), loss weights | None)
        if a.canon:  # canonicaliser: context = z_obs (K = 1), target = z_can, empty language (one null token)
            o, c = data.batch(a.bs, split)
            return o[:, None], torch.zeros(a.bs, 1, 1, device=dev), torch.zeros(a.bs, 1, dtype=torch.bool, device=dev), c.float(), None
        idx = bal(a.bs) if bal is not None and split == 0 else None
        if idx is None:  # sparse time offsets: anchors need max(offset) (or --far_clamp) future frames
            an_ = data.anchors_h(split, Hf)
            idx = an_[torch.randint(len(an_), (a.bs,), device=dev)]
        ctx, task = data.get(idx[:, None] + data.offs), data.ftask[idx]
        fi = idx[:, None] + toffs * data.delta
        fi = torch.minimum(fi, data.fend[idx][:, None] - 1) if a.far_clamp else fi
        tgt = data.get(fi if cmap is None else cmap[fi]).flatten(1, 2)
        if a.tgt_tok:  # multi-view library: only the first view is predicted; the context keeps all views
            tgt = tgt.unflatten(1, (a.n_fut, -1))[:, :, :a.tgt_tok].flatten(1, 2)
        txt, tm = tx(task, split)
        pw = None
        if split == 0 and a.lw_motion > 0:  # motion-weighted loss (weights from the clean context, before --cam_drop)
            pw = torch.ones(tgt.shape[:2], device=dev)
            mo = (tgt.float() - ctx[:, -1, :a.tgt_tok or ctx.shape[2]].float().repeat(1, a.n_fut, 1)).pow(2).mean(-1)
            if a.lw_slot:
                m3 = mo.view(len(mo), a.n_fut, -1)
                pw = pw + a.lw_motion * (m3 / m3.mean(2, keepdim=True).clamp_min(1e-6)).clamp(max=5).flatten(1)
            else:
                pw = pw + a.lw_motion * (mo / mo.mean(1, keepdim=True).clamp_min(1e-6)).clamp(max=5)
            pw = pw / pw.mean(1, keepdim=True) if not a.lw_slot else (lambda q: (q / q.mean(2, keepdim=True)).flatten(1))(pw.view(len(pw), a.n_fut, -1))
        if a.cam_drop and split == 0:  # camera dropout: u < ph drops the main view of the context, ph <= u < ph+pw the wrist view
            ph_, pw_ = (float(x) for x in a.cam_drop.split(","))
            u_ = torch.rand(len(ctx), device=ctx.device)
            dh_, dw_ = (u_ < ph_)[:, None, None, None], ((u_ >= ph_) & (u_ < ph_ + pw_))[:, None, None, None]
            ctx = torch.cat([torch.where(dh_, torch.zeros_like(ctx[:, :, :a.tgt_tok]), ctx[:, :, :a.tgt_tok]),
                             torch.where(dw_, torch.zeros_like(ctx[:, :, a.tgt_tok:]), ctx[:, :, a.tgt_tok:])], 2)
        return ctx, txt, tm, tgt.float(), pw

    nb = lambda: xb(0)
    if a.prefetch:  # the next batch is prepared in a background thread (same stream, overlaps disk reads with compute)
        from concurrent.futures import ThreadPoolExecutor
        pf = ThreadPoolExecutor(1)
        fut = [pf.submit(xb, 0)]

        def nb():
            b = fut[0].result()
            fut[0] = pf.submit(xb, 0)
            return b
    t0, i0, rp = time.time(), 0, out / "resume.pt"
    if a.resume_every and rp.exists():
        r = torch.load(rp, map_location="cpu")
        wm.load_state_dict(r["wm"]), ema.load_state_dict(r["ema"]), opt.load_state_dict(r["opt"]), sched.load_state_dict(r["sched"])
        i0 = r["step"] + 1
        if rank == 0:
            print(f"resuming after step {r['step']} ({rp})", flush=True)
    for i in range(i0, a.steps + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):  # accum independently drawn micro-batches; gradients are averaged (effective batch = bs * accum)
            ctx, txt, tm, x1, pw = nb()
            drop = torch.rand(a.bs, device=dev) < a.p_drop
            with amp():
                l = net(ctx, txt, tm, drop, x1, pw)
            (l / a.accum).backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
        opt.step(), sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(wm.parameters()), 1 - a.ema)
        if rank == 0 and i % a.log == 0:
            with torch.no_grad(), amp():  # val: EMA model, language kept, one noise level per sample
                ctx, txt, tm, x1, _ = xb(1)
                lv = fm.loss(ema, ema.context(ctx, txt, tm), x1, a.mode, a.alpha, a.p_uni)
            print(f"{i:>7} loss {l.item():.4f} val(ema) {lv.item():.4f} lr {sched.get_last_lr()[0]:.1e} "
                  f"{(time.time() - t0) / max(i - i0, 1) * 1e3:.0f}ms/it", flush=True)
        if rank == 0 and ((i % a.save == 0 and i > 0) or i == a.steps):
            torch.save({"model": ema.state_dict(), "args": vars(a), "norm": snorm, "dims": dims}, out / "ckpt.pt")
        if rank == 0 and str(i) in a.keep.split(","):
            torch.save({"model": ema.state_dict(), "args": vars(a), "norm": snorm, "dims": dims}, out / f"ckpt_s{i}.pt")
        if rank == 0 and a.resume_every and i > 0 and i % a.resume_every == 0 and i < a.steps:
            torch.save({"wm": wm.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": i}, out / "resume.tmp")
            os.replace(out / "resume.tmp", rp)
    if rank == 0 and rp.exists():  # finished: the resume point is no longer needed
        rp.unlink()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
