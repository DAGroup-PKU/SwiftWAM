"""SwiftWAM world model: a DiT-style flow-matching transformer over frozen patch features.

Context stream: K history frames (+ optional extra-view tokens of the current frame) + language tokens -> `ctx_depth`
self-attention blocks, computed once per decision. The final context tokens are
projected to per-layer cross-attention keys / values (`WM.context`).
Target stream: `n_fut` noisy future slots (each `n_tok` patch tokens) -> `depth` blocks of AdaLN(tau) self-attention +
cross-attention to the cached context + MLP -> velocity (`WM.forward`).
Parameter names are stable, so checkpoints load with `strict=True`.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def modulate(x, sh, sc):  # sh / sc: (B, d) per sample, or (B, N, d) per token (per-slot noise levels)
    return x * (1 + (sc if sc.dim() == 3 else sc[:, None])) + (sh if sh.dim() == 3 else sh[:, None])


def tsin(t, dim=256):  # sinusoidal embedding of a noise level / time value in [0, 1]
    f = torch.exp(-math.log(10000) * torch.arange(dim // 2, device=t.device) / (dim // 2))
    a = t[:, None].float() * 1000 * f
    return torch.cat([a.cos(), a.sin()], -1)


class Attn(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.h = h
        s.q, s.kv, s.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        s.qn, s.kn = nn.RMSNorm(d // h), nn.RMSNorm(d // h)  # QK norm

    def kvs(s, m):  # m (B, M, d) -> (k, v), each (B, h, M, d/h)
        B, M, _ = m.shape
        k, v = s.kv(m).view(B, M, 2, s.h, -1).permute(2, 0, 3, 1, 4)
        return s.kn(k), v

    def forward(s, x, kv=None):  # kv=None: self-attention; otherwise cross-attention to precomputed (k, v)
        B, N, d = x.shape
        q = s.qn(s.q(x).view(B, N, s.h, -1).transpose(1, 2))
        k, v = s.kvs(x) if kv is None else kv
        return s.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, d))


def mlp(d, w):
    return nn.Sequential(nn.Linear(d, w), nn.GELU(approximate="tanh"), nn.Linear(w, d))


class CBlock(nn.Module):  # context encoder block (run once per decision)
    def __init__(s, d, h):
        super().__init__()
        s.n1, s.sa, s.n2, s.mlp = nn.LayerNorm(d), Attn(d, h), nn.LayerNorm(d), mlp(d, 4 * d)

    def forward(s, x):
        x = x + s.sa(s.n1(x))
        return x + s.mlp(s.n2(x))


class Block(nn.Module):  # target stream: AdaLN(tau) self-attention + cross-attention (cached KV) + MLP
    def __init__(s, d, h):
        super().__init__()
        s.n1, s.n3 = nn.LayerNorm(d, elementwise_affine=False), nn.LayerNorm(d, elementwise_affine=False)
        s.n2, s.sa, s.ca, s.mlp = nn.LayerNorm(d), Attn(d, h), Attn(d, h), mlp(d, 4 * d)
        s.ada = nn.Linear(d, 6 * d)

    def forward(s, x, c, kv):
        a, b, g1, e, f, g2 = s.ada(c).chunk(6, -1)
        x = x + (g1 if g1.dim() == 3 else g1[:, None]) * s.sa(modulate(s.n1(x), a, b))
        x = x + s.ca(s.n2(x), kv)
        return x + (g2 if g2.dim() == 3 else g2[:, None]) * s.mlp(modulate(s.n3(x), e, f))


class KV(list):  # per-layer cross-attention (k, v) of one context (returned by WM.context)
    pass


class WM(nn.Module):
    """D: feature dim; n_tok: predicted tokens per frame (main view); K: history frames; d_txt: text-embedding dim.
    n_fut: number of target slots (time offsets are given by the training data, e.g. train --tgt_offs).
    n_xtok > 0: extra context-only tokens per frame (wrist view, train --tgt_tok); xin_zero: separate zero-initialised input
    layer `cx_in` and zero position embedding for them; xtok_last: only the current frame's extra-view tokens are used."""

    def __init__(s, D, n_tok, K, d_txt, d=512, depth=8, heads=8, ctx_depth=2, head_w=1024, n_fut=1, n_xtok=0, xin_zero=False, xtok_last=False):
        super().__init__()
        # Creation order fixes the random initialisation (keep it when editing).
        s.K, s.n_fut = K, n_fut
        s.x_in, s.c_in, s.t_in = nn.Linear(D, d), nn.Linear(D, d), nn.Linear(d_txt, d)
        s.pos = nn.Parameter(torch.randn(1, n_tok, d) * 0.02)                # spatial position
        s.fpos = nn.Parameter(torch.randn(1, K + n_fut, 1, d) * 0.02)        # time slots: K history + n_fut targets
        if n_xtok:
            s.xpos = nn.Parameter(torch.randn(1, n_xtok, d) * 0.02)          # extra-view position (view + space)
        s.ttag, s.null = nn.Parameter(torch.zeros(1, 1, d)), nn.Parameter(torch.zeros(1, 1, d))
        s.temb = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        s.cblocks = nn.ModuleList(CBlock(d, heads) for _ in range(ctx_depth))
        s.blocks = nn.ModuleList(Block(d, heads) for _ in range(depth))
        s.hn, s.hada = nn.LayerNorm(d, elementwise_affine=False), nn.Linear(d, 2 * d)
        s.head = nn.Sequential(nn.Linear(d, head_w), nn.GELU(approximate="tanh"), nn.Linear(head_w, D))  # shallow and wide
        for m in [*(b.ada for b in s.blocks), s.hada, s.head[-1]]:
            nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)
        s.cx_in, s.xlast = None, bool(xtok_last and n_xtok)
        if xin_zero and n_xtok:  # extra view starts from "no input" when fine-tuning from a single-view model
            s.cx_in = nn.Linear(D, d)
            nn.init.zeros_(s.cx_in.weight), nn.init.zeros_(s.cx_in.bias), nn.init.zeros_(s.xpos)

    def context(s, ctx, txt, tmask, drop=None):
        """ctx (B, K, T, D) normalised features (T > n_tok: the remaining tokens of each frame are context-only extra views),
        txt (B, L, Dt), tmask (B, L) bool, drop (B,) bool: drop the language (classifier-free guidance) -> KV (per-layer (k, v)).
        Padding and dropped language tokens are replaced by the learned null token (no attention mask needed)."""
        B, K, T, _ = ctx.shape
        w, hx = s.c_in.weight.dtype, None
        if T > s.pos.shape[1]:  # first n_tok tokens of each frame = predicted view; the rest = context-only extra views
            T = s.pos.shape[1]
            xl = s.xlast
            hx = ((s.cx_in if s.cx_in is not None else s.c_in)((ctx[:, -1:, T:] if xl else ctx[:, :, T:]).to(w)) + s.xpos[:, None]
                  + (s.fpos[:, K - 1:K] if xl else s.fpos[:, :K])).flatten(1, 2)
            ctx = ctx[:, :, :T]
        h = s.c_in(ctx.to(w)) + s.pos[:, None] + s.fpos[:, :K]
        h = h.reshape(B, K * T, -1)
        h = h if hx is None else torch.cat([h, hx.to(h.dtype)], 1)
        keep = tmask if drop is None else tmask & ~drop[:, None]
        t = torch.where(keep[..., None], s.t_in(txt.to(w)) + s.ttag, s.null.to(h.dtype))
        m = torch.cat([h, t.to(h.dtype)], 1)
        for b in s.cblocks:
            m = b(m)
        return KV(b.ca.kvs(m) for b in s.blocks)

    def forward(s, x, tau, kvs):
        """x (B, ns*n_tok, D) noisy target slots (the first ns target slots), tau (B,) one level per sample or (B, ns) one level
        per slot, kvs = context(...) -> velocity (B, ns*n_tok, D)."""
        B, T = len(x), s.pos.shape[1]
        ns = x.shape[1] // T
        h = s.x_in(x.to(s.x_in.weight.dtype)).view(B, ns, T, -1) + s.pos[:, None] + s.fpos[:, s.K:s.K + ns]
        h = h.flatten(1, 2)
        if tau.dim() == 2:  # per-slot noise levels (B, ns): every token uses its slot's level
            c = s.temb(tsin(tau.flatten()).to(h.dtype)).view(B, ns, 1, -1).expand(B, ns, T, -1).reshape(B, ns * T, -1)
        else:
            c = s.temb(tsin(tau).to(h.dtype))
        for b, kv in zip(s.blocks, kvs):
            h = b(h, c, kv)
        sh, sc = s.hada(c).chunk(2, -1)
        return s.head(modulate(s.hn(h), sh, sc))
