"""SwiftWAM / SwiftWAM-Async inference.

    import torch
    from swiftwam.policy import Policy, policy_args
    pol = Policy(policy_args(wm="runs/libero/wm_stage2/ckpt.pt", idm="runs/libero/idm_s0.pt",
                             idm_ens="runs/libero/idm_s1.pt,runs/libero/idm_s2.pt", n_env=1), torch.device("cuda"))
    row = pol.text_row("put the bowl on the plate")                   # instruction -> language-table row (encoded once)
    acts = pol.step([obs], [row], fresh=[True], proprio=[q])          # first decision of an episode, then fresh=[False]
    for x in acts[0, :pol.a.exec]: obs, q = env_step(x)               # execute the first --exec actions, decide again

Observations are uint8 RGB frames at the resolution of the training renders (256 x 256): one image for WMs without wrist context,
(main, wrist) for WMs with one wrist view (LIBERO recipe), (head, left wrist, right wrist) for WMs with two wrist views (RoboTwin
recipe). Several environments can be batched: one item per env, `slots` = their indices (< --n_env).

One decision (= 2 environment steps = one 10 Hz visual frame for --exec 2):
  frames -> frozen encoder (layer-averaged patch features, normalized with the WM checkpoint's statistics)
         -> optional canonicalizer (--canon, load_canon / canonize below) -> K-frame history (first frame repeated at episode start)
         -> WM: rolling multi-horizon denoising over sparse time-offset slots (--roll k,delta,W, fm.msroll). The clean estimate of every
            absolute future frame is cached and shifted by one frame per decision; each slot is re-noised to its level when it "arrives"
            and denoised with k Euler steps (default k = 1, delta = 0); a slot without an exact estimate borrows the nearest cached one
            within W frames (default W = 8). The first decision of an episode samples the whole plan synchronously (--sampler, default scratch4).
            Language classifier-free guidance --cfg (default 3). WMs trained with --canon_slot (RoboTwin) predict a t+0 slot, which
            replaces the current frame in the IDM's (canonical) history. WMs trained with --tgt_tok take the wrist view(s) of the
            current frame as extra context tokens.
         -> Flow-IDM: history z_{t-ih..t} + plan z_{t+1..t+H} (+ wrist, + proprioception) -> 2H actions, --fsteps Euler steps (default 2);
            --idm_ens: other training seeds decode the same plan, chunks are averaged in the standardized space (e.g. 3 seeds).
  --idm_stale obs (SwiftWAM-Async): the IDM reads the previous decision's clean plan shifted by one frame (with the raw current
    observation as the current frame of the canonical history); the WM context + rolling step run after the action has been
    returned (Policy.roll_commit) and write the cache for the next decision. The first decision of an episode stays synchronous.
"""
import argparse
import json
import re
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch


def policy_parser():
    """Arguments of Policy (policy_args() gives the defaults = the SwiftWAM inference settings)."""
    p = argparse.ArgumentParser()
    a = p.add_argument
    a("--wm", default="", help="WM checkpoint")
    a("--idm", default="", help="Flow-IDM checkpoint")
    a("--idm_ens", default="", help="comma-separated IDM checkpoints of other training seeds: each decodes the same plan and the chunks are "
                                    "averaged with --idm's in the standardized space (e.g. 3 seeds)")
    a("--sampler", default="scratch4", help="synchronous sampler of the first decision of an episode (idm.SAMPLERS)")
    a("--cfg", type=float, default=3.0, help="language classifier-free guidance weight of the WM")
    a("--roll", default="1,0,8", help="rolling denoising k[,delta[,W]]: k Euler steps per decision, re-noising delta (uniform time), slots without an exact "
                                 "cached estimate borrow the nearest one within W frames ")
    a("--fsteps", type=int, default=2, help="Euler steps of the flow IDM head (0 = the checkpoint's training value)")
    a("--idm_stale", default="", choices=["", "obs"], help="obs = SwiftWAM-Async: the IDM reads the previous clean plan shifted by one frame, "
                                                         "the WM step runs after the action (Policy.roll_commit)")
    a("--canon", default="", help="feature canonicalizer checkpoint (train.py --canon, configs/libero/canon.sh); applied to every new main-camera observation")
    a("--text_model", default="google/flan-t5-large", help="text encoder of text_row() (must match the WM's table)")
    a("--wm_data", default="", help="data root to read feats/<encoder>/info.json and text/<text>.pt from (default: the WM checkpoint's --data)")
    a("--n_env", type=int, default=10, help="environment slots (batch) kept by the policy")
    a("--exec", type=int, default=2, help="actions executed per decision (2 = one WM frame)")
    a("--ensemble", type=float, default=-1.0,
      help=">= 0: ACT-style temporal ensembling of the executed actions in step() (0.01 for the RoboTwin recipe); < 0: off")
    return p


def policy_args(**kw):
    """Policy defaults (empty command line) with overrides."""
    ns = policy_parser().parse_args([])
    for k, v in kw.items():
        assert hasattr(ns, k), k
        setattr(ns, k, v)
    return ns


def data_root(a, wa):
    """Data root of the WM (feats/<encoder>/info.json, text/<text>.pt): --wm_data if given, else the checkpoint's --data."""
    return Path(a.wm_data or wa.data)


def enc_info(root, encoder, encoders):
    """feats/<encoder>/info.json of the data root; when it is missing, inferred from the encoder name: base = the longest ENCODERS key that
    prefixes it (dinov3_vits16xw -> dinov3_vits16, dinov2_vits14hwf -> dinov2_vits14), layers 3/6/9/12, input 224 for DINOv2 / 256 otherwise."""
    f = root / f"feats/{encoder}/info.json"
    if f.exists():
        return json.loads(f.read_text())
    base = max((k for k in encoders if encoder.startswith(k)), key=len)
    return {"base": base, "layers": [3, 6, 9, 12], "img": 224 if base.startswith("dinov2") else 256}


class Policy:
    def __init__(s, a, dev):
        from . import fm, idm
        from .encode import ENCODERS
        from .train import build
        s.a, s.dev, s.idm, s.fm = a, dev, idm, fm
        ck = torch.load(a.wm, map_location="cpu")
        s.wa = wa = Namespace(**ck["args"])
        s.mu, s.sd = (ck["norm"][k].to(dev) for k in ("mu", "sd"))
        root = data_root(a, wa)
        info = enc_info(root, wa.encoder, ENCODERS)
        hf, load = ENCODERS[info.get("base", wa.encoder)]
        s.enc = load(hf, info["layers"], info["img"], dev)
        tf = root / f"text/{wa.text}.pt"
        if tf.exists():
            t = torch.load(tf)
            s.temb, s.tmask = t["emb"].to(dev), t["mask"].to(dev)
            if s.temb.dim() == 4:  # training table with paraphrase columns: column 0 = original instruction
                s.temb, s.tmask = s.temb[:, 0], s.tmask[:, 0]
        else:  # no training table next to the checkpoint: empty table; instructions are encoded online (text_row)
            L = int(m_.group(1)) if (m_ := re.search(r"(\d+)$", str(wa.text))) else 64
            s.temb = torch.zeros(0, L, ck["dims"][2], dtype=torch.float16, device=dev)
            s.tmask = torch.zeros(0, L, dtype=torch.bool, device=dev)
        ick = torch.load(a.idm, map_location="cpu")
        s.net, s.na, s.st = idm.make(ick, dev)  # language-blind Flow-IDM on the near plan t+1..t+H
        s.nw = s.na.wrist  # wrist frames read by the IDM (0 = main camera only)
        s.npf = len(idm.poffs(s.na)) if s.na.proprio else 0  # proprioception frames
        if a.fsteps:
            s.net.steps = a.fsteps
        s.enets = []  # --idm_ens
        for pth in filter(None, a.idm_ens.split(",")):
            en, ea, est = idm.make(torch.load(pth, map_location="cpu"), dev)
            assert all((getattr(ea, k, None) or None) == (getattr(s.na, k, None) or None) for k in ("H", "ih", "wrist", "proprio")), \
                f"--idm_ens {pth}: input configuration differs from --idm"
            assert all(torch.allclose(est[k].float().cpu(), s.st[k].float().cpu()) for k in s.st), f"--idm_ens {pth}: action statistics differ"
            if a.fsteps:
                en.steps = a.fsteps
            s.enets.append(en)
        if s.nw:
            s.wmu, s.wsd = (ick["wnorm"][k].to(dev) for k in ("mu", "sd"))
            s.wpk = int(round((256 / (ick["args"].get("wT", 0) or 256)) ** 0.5))  # wrist stream pooled k x k (wT < 256)
            s.wT = int(ick["args"].get("wT", 0) or 0)
        s.wm = build(wa, ck["dims"]).to(dev).eval()
        s.wm.load_state_dict(ck["model"])
        s.K, s.dims = wa.K, (ck["dims"][1], ck["dims"][0])
        tt = int(getattr(wa, "tgt_tok", 0) or 0)  # tokens of the predicted view; the rest of a frame are context-only wrist tokens (train --tgt_tok)
        nx = s.dims[0] - tt if tt else 0
        s.xwk = max(1, int(round((tt / nx) ** 0.5))) if nx else 1
        s.xw = bool(nx) and nx == tt // s.xwk ** 2  # one wrist view, pooled xwk x xwk: encode() takes (main, wrist); two wrist views: (head, left, right)
        s.hist = s.whist = s.phist = None  # step(): per-slot feature / wrist / proprioception histories
        s._ens, s._rows, s._embed = [[] for _ in range(a.n_env)], {}, None
        s.cslot, s.chist, s._pend, s.stl = bool(getattr(wa, "canon_slot", False)), None, None, a.idm_stale
        assert a.roll and getattr(wa, "tgt_offs", "") and getattr(wa, "mode", "abs") == "abs" and int(getattr(wa, "delta", 1)) == 1, \
            "this code runs the rolling multi-horizon path (--roll) of sparse time-offset WMs (train --tgt_offs, --mode abs)"
        assert not s.cslot or wa.tgt_offs.split(",")[0] == "0", "--canon_slot WMs have the t+0 slot first"
        s.rw = s.rv = None  # rolling cache: latest clean estimate of every absolute future frame (per env), and whether it exists

    def ac(s):  # bf16 autocast on CUDA (no-op on CPU)
        return torch.autocast("cuda", torch.bfloat16, enabled=s.dev.type == "cuda")

    @torch.no_grad()
    def encode_head(s, imgs):  # main camera only: uint8 (B,H,W,3) -> normalized fp16 (B,T,D), canonicalized with --canon
        x = torch.from_numpy(np.stack(imgs)).to(s.dev)
        with s.ac():
            f = s.enc(x).float()
        z = ((f - s.mu) / s.sd).half()
        return s.canonize(z) if s.a.canon else z

    @torch.no_grad()
    def encode(s, imgs):
        """Observations -> WM features (B,T,D) [, IDM wrist stream (B,wT,D) for IDMs with wrist input]. Items (head, left wrist, right wrist):
        encode_two_wrists. One wrist view (s.xw): items (main, wrist); the main view as encode_head (incl. --canon), the wrist view k x k pooled
        and normalized with the WM's statistics appended as context tokens; IDMs that read the wrist get their own stream (pooled to wT,
        normalized with the IDM's wnorm). WMs without wrist context: items = main-camera images (encode_head)."""
        if isinstance(imgs[0], (tuple, list)) and len(imgs[0]) == 3:
            z, zw = encode_two_wrists(s, imgs, getattr(s, "wT", 0) or s.dims[0])
            return (z, zw) if s.nw else z
        if not s.xw:
            assert not s.nw, "wrist IDMs without a multi-view WM are not supported"
            return s.encode_head(imgs)
        from .data import pool
        x = torch.from_numpy(np.stack([q[0] for q in imgs] + [q[1] for q in imgs])).to(s.dev)
        with s.ac():
            fa, fw = s.enc(x).float().chunk(2)
        T0 = fa.shape[1]
        mu, sd = (s.mu, s.sd) if s.mu.dim() == 1 else (s.mu[:T0], s.sd[:T0])  # per-view statistics: main-view rows first
        mw, sw_ = (s.mu, s.sd) if s.mu.dim() == 1 else (s.mu[T0:], s.sd[T0:])
        z = ((fa - mu) / sd).half()
        z = s.canonize(z, (mu, sd) if s.mu.dim() == 1 else (mu[0], sd[0])) if s.a.canon else z
        w = ((pool(fw, s.xwk).float() - mw) / sw_).half()
        if s.nw:
            wi = pool(fw, s.wpk) if s.wpk > 1 else fw
            return torch.cat([z, w.to(z.dtype)], 1), ((wi.float() - s.wmu) / s.wsd).half()
        return torch.cat([z, w.to(z.dtype)], 1)

    @torch.no_grad()
    def canonize(s, z, norm=None):  # norm: the canonicalizer's expected (mu, sd), default the WM's
        if not hasattr(s, "cm"):  # loaded at the first call (its random init happens here)
            s.cm, s.ca, cn = load_canon(s.a.canon, s.dev)
            assert all(torch.equal(cn[k].to(s.dev), x) for k, x in zip(("mu", "sd"), norm or (s.mu, s.sd))), "canonicalizer and WM normalization differ"
        return canonize(s.cm, s.ca, z).half()

    def _cache(s, hist, offs):
        if s.rw is None:  # only the predicted view's tokens are cached (context-only extra views of --tgt_tok WMs are not)
            s.rw = torch.zeros(s.a.n_env, int(offs.max()) + 1, s.wm.pos.shape[1], hist.shape[3], device=hist.device)
            s.rv = torch.zeros(s.a.n_env, int(offs.max()) + 1, dtype=torch.bool, device=hist.device)

    def _slots(s, slots, fresh, offs, v):
        """Shift the cache of these envs by one frame -> (c, ok) (B, L, ...) and the start estimates of the slots (cs, hs) (B, n, ...);
        slots without an exact estimate borrow the nearest cached one within W = v[2] frames."""
        B = len(slots)
        c = torch.cat([s.rw[slots][:, 1:], torch.zeros_like(s.rw[slots][:, :1])], 1)
        ok = torch.cat([s.rv[slots][:, 1:], torch.zeros_like(s.rv[slots][:, :1])], 1) & ~fresh[:, None]
        cs, hs = c[:, offs], ok[:, offs]
        if len(v) > 2 and v[2] > 0:
            d = (torch.arange(c.shape[1], device=c.device)[None, None] - offs[None, :, None]).abs().float().expand(B, -1, -1).masked_fill(~ok[:, None], float("inf"))
            dm, j = d.min(-1)
            use = ~hs & (dm <= v[2])
            cs, hs = torch.where(use[..., None, None], c[torch.arange(B, device=c.device)[:, None], j], cs), hs | use
        return c, ok, cs, hs

    @torch.no_grad()
    def rolling(s, hist, txt, tm, slots, fresh, kw):
        """One rolling decision (fm.msroll) -> (B, n_fut, T, D) clean plan. New episodes: synchronous sampling with --sampler."""
        v = [float(x) for x in s.a.roll.split(",")]
        n, B = s.wm.n_fut, len(hist)
        offs = torch.tensor([int(x) for x in s.wa.tgt_offs.split(",")], device=hist.device)
        s._cache(hist, offs)
        c, ok, cs, hs = s._slots(slots, fresh, offs, v)
        kv = s.wm.context(hist, txt, tm)
        kvn = s.wm.context(hist, txt, tm, drop=torch.ones(B, dtype=torch.bool, device=hist.device)) if s.a.cfg != 1.0 else None
        p, _ = s.fm.msroll(s.wm, kv, cs, hs, s.wa.alpha, int(v[0]), v[1] if len(v) > 1 else 0.0, cfg=s.a.cfg, kv_null=kvn)
        if fresh.any():
            i = fresh.nonzero().squeeze(1)
            p[i] = s.fm.rollout(s.wm, hist[i], txt[i], tm[i], n, s.wa.mode, alpha=s.wa.alpha, cfg=s.a.cfg, **kw)[0].float()
        c[:, offs], ok[:, offs] = p[:, :len(offs)], True
        s.rw[slots], s.rv[slots] = c, ok
        return p

    @torch.no_grad()
    def rolling_pre(s, hist, txt, tm, slots, fresh, kw):
        """--idm_stale (Async), first half: the IDM's plan = the previous decision's clean estimates shifted by one frame (borrowing as in rolling);
        the noised window of this decision's WM step is drawn now (fm.msroll_init) and denoised in roll_commit after the action.
        New episodes: synchronous sampling (serial, as in rolling); the IDM reads that plan."""
        v = [float(x) for x in s.a.roll.split(",")]
        n = s.wm.n_fut
        offs = torch.tensor([int(x) for x in s.wa.tgt_offs.split(",")], device=hist.device)
        s._cache(hist, offs)
        c, ok, cs, hs = s._slots(slots, fresh, offs, v)
        ch = v[1] if len(v) > 1 else 0.0
        x0, us = s.fm.msroll_init(cs, hs, s.wa.alpha, ch)
        xs, pf = cs.float().clone(), None
        if fresh.any():
            i = fresh.nonzero().squeeze(1)
            pf = s.fm.rollout(s.wm, hist[i], txt[i], tm[i], n, s.wa.mode, alpha=s.wa.alpha, cfg=s.a.cfg, **kw)[0].float()
            xs[i] = pf
        s._pend = (hist, txt, tm, slots, fresh, c, ok, offs, cs, hs, x0, us, int(v[0]), ch, pf)
        return xs

    @torch.no_grad()
    def roll_commit(s):  # --idm_stale, second half: the WM step conditioned on this observation; clean estimates -> cache (new episodes: the synchronous plan)
        hist, txt, tm, slots, fresh, c, ok, offs, cs, hs, x0, us, k, ch, pf = s._pend
        s._pend = None
        kv = s.wm.context(hist, txt, tm)
        kvn = s.wm.context(hist, txt, tm, drop=torch.ones(len(hist), dtype=torch.bool, device=hist.device)) if s.a.cfg != 1.0 else None
        p, _ = s.fm.msroll(s.wm, kv, cs, hs, s.wa.alpha, k, ch, cfg=s.a.cfg, kv_null=kvn, init=(x0, us))
        if pf is not None:
            p[fresh.nonzero().squeeze(1)] = pf
        c[:, offs], ok[:, offs] = p, True
        s.rw[slots], s.rv[slots] = c, ok
        if s.cslot:  # the t+0 output of this frame exists only now: it replaces the raw observation put into the canonical history
            s.chist[slots, -1] = p[:, 0, :s.chist.shape[2]].to(s.chist.dtype)

    @torch.no_grad()
    def act(s, hist, ti, slots, fresh, wh=None, ph=None):
        """hist (B,K,T,D) fp16 normalized features, ti (B,) language-table rows, slots (B,) env indices, fresh (B,) bool new episode,
        wh (B,nw,wT,D) wrist history, ph (B,npf,dp) raw proprioception history -> actions (B, 2H, adim) numpy."""
        txt, tm = s.temb[ti], s.tmask[ti]
        with s.ac():
            kw = s.idm.SAMPLERS[s.a.sampler]
            p = s.rolling_pre(hist, txt, tm, slots, fresh, kw) if s.stl else s.rolling(hist, txt, tm, slots, fresh, kw)
            hc = None
            if s.cslot:  # t+0 slot = canonical estimate of the current frame -> the IDM's canonical history; the plan keeps t+1 onwards
                if s.chist is None:  # predicted view only (the WM's context-only views are not part of the t+0 slot)
                    s.chist = torch.zeros(s.a.n_env, hist.shape[1], p.shape[2], hist.shape[3], dtype=hist.dtype, device=hist.device)
                cur = p[:, 0, :hist.shape[2]].to(hist.dtype)
                if s.stl == "obs":  # Async: this frame's t+0 output comes after the action; the raw observation stands in until roll_commit
                    cur = torch.where(fresh[:, None, None], cur, hist[:, -1, :cur.shape[1]])
                hc = torch.cat([s.chist[slots, 1:], cur[:, None]], 1)
                hc = torch.where(fresh[:, None, None, None], cur[:, None].expand_as(hc), hc)  # new episode: whole history = first frame
                s.chist[slots], p = hc, p[:, 1:]
            seq = torch.cat([(hist if hc is None else hc)[:, :, :p.shape[2]], p.to(hist.dtype)], 1)  # IDM main-camera frames: history, then the plan
            x = seq[:, s.K - 1 - s.na.ih: s.K + s.na.H]
            out = s.net(x, zw=wh, zp=ph).float()
            if s.enets:  # --idm_ens: same plan / history / proprioception, chunks averaged in the standardized space
                out = torch.stack([out] + [en(x, zw=wh, zp=ph).float() for en in s.enets]).mean(0)
        acts = s.idm.clip(s.idm.decode(out.float(), s.st), s.st)
        if s._pend is not None:  # Async: the action is on the host (end of the frame -> action path); then the WM step
            out = acts.cpu().numpy()
            with s.ac():
                s.roll_commit()
            return out
        return acts.cpu().numpy()  # OSC actions clipped to [-1, 1]; RoboTwin joint targets are not clipped

    @torch.no_grad()
    def step(s, obs, rows, slots=None, fresh=None, proprio=None):
        """One decision for a batch of env slots -> actions (B, 2H, adim) numpy; execute the first --exec of every item.
        obs: one observation per item (see encode); rows: language-table rows (text_row); slots: env slot of every item, < --n_env (default
        0..B-1); fresh: True on the first decision of an episode (default False); proprio: (B, pdim) raw proprioception for IDMs trained with
        --proprio. The K-frame feature / wrist / proprioception histories of every slot are kept here (a new episode starts with its first
        frame repeated); --ensemble >= 0 adds temporal ensembling per slot."""
        dev, B = s.dev, len(obs)
        sl = list(range(B)) if slots is None else [int(x) for x in slots]
        fl = [False] * B if fresh is None else [bool(x) for x in fresh]
        z = s.encode(list(obs))
        z, zw = z if s.nw else (z, None)
        if s.hist is None:
            T, D = s.dims
            s.hist = torch.zeros(s.a.n_env, s.K, T, D, dtype=torch.float16, device=dev)
            s.whist = torch.zeros(s.a.n_env, s.nw, getattr(s, "wT", 0) or T, D, dtype=torch.float16, device=dev) if s.nw else None
            s.phist = torch.zeros(s.a.n_env, s.npf, s.na.pdim, device=dev) if s.npf else None
        idx = torch.tensor(sl, device=dev)
        fr = torch.tensor(fl, device=dev)[:, None, None, None]
        h = torch.cat([s.hist[idx, 1:], z[:, None]], 1)
        s.hist[idx] = h = torch.where(fr, z[:, None].expand_as(h), h)  # new episode: whole history = first frame
        wh = ph = None
        if s.nw:
            wh = torch.cat([s.whist[idx, 1:], zw[:, None]], 1)
            s.whist[idx] = wh = torch.where(fr, zw[:, None].expand_as(wh), wh)
        if s.npf:
            pv = torch.from_numpy(np.asarray(proprio, dtype=np.float32)).to(dev)
            ph = torch.cat([s.phist[idx, 1:], pv[:, None]], 1)
            s.phist[idx] = ph = torch.where(fr[..., 0], pv[:, None].expand_as(ph), ph)
        acts = s.act(h, torch.tensor([int(r) for r in rows], device=dev), idx, fr.flatten(), wh, ph)
        if s.a.ensemble >= 0:
            acts = temporal_ensemble(acts, sl, dict(zip(sl, fl)), s._ens, s.a.ensemble, s.a.exec)
        return acts

    def text_row(s, lang):
        """Instruction -> row of the language table: encoded with --text_model (padded like the training table) and appended once."""
        if lang not in s._rows:
            if s._embed is None:
                from .encode import text_encoder
                tm = s.a.text_model.split("/")[-1]
                assert s.wa.text == tm or s.wa.text.startswith(tm + "_"), f"--text_model {s.a.text_model} does not match the WM's language table {s.wa.text}"
                s._embed = text_encoder(s.a.text_model, s.dev, maxlen=s.temb.shape[-2])
            e, m, _ = s._embed([lang])
            s._rows[lang] = len(s.temb)
            s.temb, s.tmask = torch.cat([s.temb, e.to(s.temb.dtype)]), torch.cat([s.tmask, m])
        return s._rows[lang]


@torch.no_grad()
def encode_two_wrists(pol, ob, wT):
    """ob items = (head, left wrist, right wrist) uint8 -> (WM features (B,T,D): head tokens (Policy.encode_head) + both wrists pooled by the
    factor implied by the WM dims (1 = unpooled 16x16 for the configs/ recipes) and normalized with the WM's statistics; IDM wrist stream
    (B,wT,D): both wrists pooled to wT/2 tokens each, normalized with the IDM's wnorm, or None for IDMs without wrist input)."""
    from .data import pool
    T, dev = pol.dims[0], pol.dev
    z = pol.encode_head([o[0] for o in ob])
    nx = T - z.shape[1]
    x = torch.from_numpy(np.stack([o[j] for j in (1, 2) for o in ob])).to(dev)
    with pol.ac():
        f = pol.enc(x)
    wl_, wr_ = pool(f, int(round((f.shape[1] / (nx // 2)) ** 0.5))).chunk(2)
    zw_ = None
    if pol.nw:  # same encoder call, pooled to the IDM's token count
        wl0, wr0 = f.chunk(2)
        k_ = int(round((f.shape[1] / (wT // 2)) ** 0.5))
        zw_ = ((torch.cat([pool(wl0, k_), pool(wr0, k_)], 1).float() - pol.wmu) / pol.wsd).half()
    return torch.cat([z, ((torch.cat([wl_, wr_], 1).float() - pol.mu) / pol.sd).half()], 1), zw_


def temporal_ensemble(acts, act_, fresh, ens, m, ex):
    """ACT-style temporal ensembling (--ensemble m) of the chunks acts (B, n, adim) of env slots act_ (fresh[w]: new episode): every
    executed action = weighted mean of all earlier predictions covering it, weight exp(-m (age_max - age)) (the oldest prediction gets the
    largest weight, as ACT); ex = actions executed per decision. ens[w] keeps (not yet executed part, age)."""
    acts = np.array(acts, copy=True)
    for i, w in enumerate(act_):
        if fresh[w]:
            ens[w] = []
        ens[w] = [(c[ex:], g + 1) for c, g in ens[w] if len(c) > ex] + [(acts[i], 0)]
        L = min(ex, len(acts[i]))
        num, den = np.zeros_like(acts[i, :L]), np.zeros((L, 1), np.float32)
        for c, g in ens[w]:
            k = min(L, len(c))
            wt = np.exp(-m * (max(x for _, x in ens[w]) - g))
            num[:k] += wt * c[:k]
            den[:k] += wt
        acts[i, :L] = num / den
    return acts


# ---------------- test-time feature canonicalization ----------------
# The canonicalizer maps the frozen features z_obs of a perturbed observation (camera / lighting / 2D image augmentation) to the
# features z_can of the same simulator state under the canonical camera and lighting, which the WM and the IDM saw in training.
# It is a WM (train.py --canon <paired roots> --K 1 --n_fut 1, empty language; data.Pairs): z_obs is the single context frame, the
# single target slot is z_can, sampled from pure noise with 4 Euler steps.

def load_canon(path, dev):  # canonicalizer checkpoint -> (eval-mode model, args, norm)
    from .train import build
    ck = torch.load(path, map_location="cpu")
    ma = Namespace(**ck["args"])
    m = build(ma, ck["dims"]).to(dev).eval()
    m.load_state_dict(ck["model"])
    return m, ma, ck["norm"]


@torch.no_grad()
def canonize(m, ma, z):
    """z (B, T, D) normalized features -> canonicalized (B, T, D) float."""
    from . import fm
    B, dev = len(z), z.device
    with torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"):
        kv = m.context(z[:, None], torch.zeros(B, 1, 1, device=dev), torch.zeros(B, 1, dtype=torch.bool, device=dev))
        return fm.sample(m, kv, z.float(), ma.mode, steps=4, alpha=ma.alpha)[0].float()
