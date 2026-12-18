"""Linear flow matching: x_tau = (1 - tau) eps + tau x1 (tau = 1 is the data end), velocity u = x1 - eps,
score s = -(x - tau u) / (1 - tau). Only the absolute-target mode ("abs") is supported.

Shifted schedule: tau = shift(u, alpha) = u / (alpha - (alpha - 1) u); alpha > 1 biases levels towards the noise end.
"""
import torch
import torch.nn.functional as F


def shift(u, a):  # uniform time u -> noise level tau
    return u / (a - (a - 1) * u)


def loss(model, kvs, x1, mode="abs", alpha=3.0, p_uni=0.3, pw=None, slots=0, roll=0.0, roll_sort=False, sw=None):
    """Flow-matching velocity loss. x1 (B, N, D) clean targets (N = slots * tokens per slot when slots > 0).
    pw (B, N): per-token loss weights (train --lw_motion; mean 1).
    slots > 0: one noise level per slot. With probability `roll` a sample uses a rolling profile, otherwise all of its slots
      share one level. Rolling profile: roll_sort -> i.i.d. U(0,1) sorted in descending order (near slots cleaner than far
      slots); otherwise u_j = 1 - (j + phi) / slots, phi ~ U[0,1). The two random draws of a removed per-slot jitter (now 0) stay in
      the computation, so the random stream equals the original training code's, also under torch.compile.
      Synchronous levels: tau = u with probability p_uni, else shift(u, alpha).
    sw (slots,): per-slot loss weights (train --hw; mean 1).
    slots = 0: one level per sample (used by the --canon feature-canonicaliser and for validation)."""
    assert mode == "abs", mode
    B, dev = x1.shape[0], x1.device
    if slots:
        u = torch.rand(B, slots, device=dev)
        ts = torch.where(torch.rand(B, slots, device=dev) < p_uni, u, shift(u, alpha))
        if roll > 0:
            if roll_sort:
                ur = torch.rand(B, slots, device=dev).sort(1, descending=True).values
            else:
                ur = 1 - (torch.arange(slots, device=dev) + torch.rand(B, 1, device=dev)) / slots
            ur = (ur - 0.0 * torch.rand(B, slots, device=dev) * (torch.rand(B, 1, device=dev) < 0.5)).clamp(0, 1)  # removed jitter: draws kept
            ts = torch.where(torch.rand(B, 1, device=dev) < roll, shift(ur, alpha), ts[:, :1].expand(-1, slots))
        t = ts.repeat_interleave(x1.shape[1] // slots, 1)[..., None]
        e = torch.randn_like(x1)
        xt, v = (1 - t) * e + t * x1, x1 - e
        u = model(xt, ts, kvs)
        w = (1.0 if pw is None else pw) * (1.0 if sw is None else sw.repeat_interleave(x1.shape[1] // slots)[None])
        return F.mse_loss(u.float(), v.float()) if pw is None and sw is None else (((u.float() - v.float()) ** 2).mean(-1) * w).mean()
    u = torch.rand(B, device=dev)
    t = torch.where(torch.rand(B, device=dev) < p_uni, u, shift(u, alpha))[:, None, None]
    e = torch.randn_like(x1)
    xt, v = (1 - t) * e + t * x1, x1 - e
    u = model(xt, t.flatten(), kvs)
    return F.mse_loss(u.float(), v.float()) if pw is None else (((u.float() - v.float()) ** 2).mean(-1) * pw).mean()


def cat_kv(a, b):  # concatenate two context KVs along the batch dim (e.g. conditional + unconditional for CFG)
    return type(a)((torch.cat([k1, k2]), torch.cat([v1, v2])) for (k1, v1), (k2, v2) in zip(a, b))


@torch.no_grad()
def sample(model, kv, z_t, mode, steps=10, alpha=3.0, cfg=1.0, kv_null=None):
    """Synchronous sampling of all target slots -> (x (B, N, D) normalised features, NFE).
    Euler integration of the shifted grid from pure noise (tau = 0) to 1; z_t gives the shape. cfg != 1 needs kv_null (the
    context with the language dropped): v = v_null + cfg (v_cond - v_null)."""
    assert mode == "abs", mode
    z_t = z_t.float()
    dev, nfe = z_t.device, 0
    kvc = cat_kv(kv, kv_null) if cfg != 1.0 else kv

    def u(x, t):
        nonlocal nfe
        nfe += 1
        tt = torch.full((len(x),), t, device=dev)
        if cfg == 1.0:
            return model(x, tt, kvc)
        uc, un = model(torch.cat([x, x]), torch.cat([tt, tt]), kvc).chunk(2)
        return un + cfg * (uc - un)

    x = torch.randn_like(z_t)
    ts = shift(torch.linspace(0, 1, steps + 1), alpha).tolist()
    for t0, t1 in zip(ts[:-1], ts[1:]):  # Euler 0 -> 1
        x = x + (t1 - t0) * u(x, t0)
    return x, nfe


@torch.no_grad()
def msroll_init(c, has, alpha, churn=0.0):
    """State before the msroll denoising step (identical to msroll's own initialisation; SwiftWAM-Async draws it before the action):
    -> (x (B, n*T, D) every slot noised back to its level, us (B, n) uniform-time levels)."""
    B, n, T, D = c.shape
    rk = torch.arange(n, device=c.device)[None]
    us = torch.where(has, (1 - (rk + 1) / n - churn).clamp_min(0), torch.zeros(B, n, device=c.device))
    t = shift(us, alpha)
    return (t[..., None, None] * c.float() + (1 - t[..., None, None]) * torch.randn(B, n, T, D, device=c.device)).flatten(1, 2), us


@torch.no_grad()
def msroll(model, kv, c, has, alpha, k=1, churn=0.0, cfg=1.0, kv_null=None, init=None):
    """One rolling multi-horizon decision (sparse time-offset slots, e.g. train --tgt_offs 1,...,8,16,24,32).
    c (B, n, T, D): the latest clean estimate for the absolute time of every slot; has (B, n): whether it exists.
    Slots with an estimate are noised back (fresh noise) to u_j = 1 - (j + 1) / n - churn (near slots light, far slots heavy);
    slots without one (new far frame, new episode) start from pure noise. All slots are then denoised together to the clean
    end with k Euler steps conditioned on the new context. -> (clean estimates (B, n, T, D), NFE).
    init = (x, us) from msroll_init: skips the noising (SwiftWAM-Async)."""
    B, n, T, D = c.shape
    kvc = cat_kv(kv, kv_null) if cfg != 1.0 else kv
    x, us = msroll_init(c, has, alpha, churn) if init is None else init
    for i in range(k):
        ta, tb = shift(us + (1 - us) * (i / k), alpha), shift(us + (1 - us) * ((i + 1) / k), alpha)
        if cfg == 1.0:
            v = model(x, ta, kvc).float()
        else:
            uc, un = model(torch.cat([x, x]), torch.cat([ta, ta]), kvc).float().chunk(2)
            v = un + cfg * (uc - un)
        x = x + (tb - ta).repeat_interleave(T, 1)[..., None] * v
    return x.unflatten(1, (n, T)), k


@torch.no_grad()
def rollout(model, ctx, txt, tmask, H, mode, **kw):
    """Autoregressive synchronous rollout of H frames (the model emits n_fut slots per call). ctx (B, K, T, D) ->
    (preds (B, H, n_tok, D), mean NFE per call). kw go to `sample` (steps, alpha, cfg, ...); CFG drops only the language.
    Context-only extra-view tokens (T > n_tok) of predicted frames are copied from the last observed frame."""
    out, nfe, K, n = [], 0, ctx.shape[1], getattr(model, "n_fut", 1)
    null = torch.ones(len(ctx), dtype=torch.bool, device=ctx.device)
    while len(out) < H:
        kv = model.context(ctx, txt, tmask)
        kvn = model.context(ctx, txt, tmask, drop=null) if kw.get("cfg", 1.0) != 1.0 else None
        Tm = model.pos.shape[1]
        z0 = ctx[:, -1, :Tm].repeat(1, n, 1)
        z, k = sample(model, kv, z0, mode, kv_null=kvn, **kw)
        z = z.unflatten(1, (n, -1))
        out.extend(z.unbind(1))
        nfe += k
        if ctx.shape[2] > Tm:
            z = torch.cat([z, ctx[:, -1:, Tm:].expand(-1, n, -1, -1).to(z.dtype)], 2)
        ctx = torch.cat([ctx, z.to(ctx.dtype)], 1)[:, -K:]
    return torch.stack(out[:H], 1), nfe / len(out)
