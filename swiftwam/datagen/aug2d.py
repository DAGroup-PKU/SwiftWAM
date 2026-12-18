"""Offline 2D pixel augmentation of whole demonstrations (one fixed parameter set per augmented copy, broadcast to all frames).

Order of operations per view: static-region patches -> geometry -> FDA amplitude mixing / shadow field -> photometric -> optics
(blur / haze / noise) -> clip and quantise. Copy v = 1 is light (photometric + FDA only); v >= 2 enables all four families.
Parameters: draw(task, k, v, profile) with numpy default_rng([v, k, crc32(task), seed0]); every view of a copy shares the
photometric / FDA parameters, patches and per-view noise use per-view seeds. Augmentation reads only frame 0 of the clean
episode (FDA reference, contrast centre, patch brightness) plus its per-pixel temporal std (to find static regions for patches).
"""
import json
import zlib

import numpy as np

PROFILES = {
    # RoboTwin: head + left / right wrist; seed base 20271127; wrist geometry = small translation; wrist gripper box x 10-55 pct, y >= 60 pct
    "robotwin": dict(views=("rgb", "wl", "wr"), seed0=20271127, demo_key=True, wrist_geo=True, grip=("box", (0.10, 0.55, 0.60))),
    # LIBERO: agentview + eye-in-hand; seed base 20271128 (task string "suite/task"); geometry on the head only; wrist rows y >= 70 pct
    "libero": dict(views=("rgb", "wrist"), seed0=20271128, demo_key=False, wrist_geo=False, grip=("rows", 0.70)),
}
H = W = 256
FDA_CLIP = (0.5, 2.0)  # clip of the per-frequency FDA gain


# ---------------- parameters (drawn once per augmented copy, fixed for the whole episode) ----------------
def draw(task, k, v, profile):
    """-> JSON-serialisable parameter dict. v = 1: light photometric + light FDA only; v >= 2: all four families.
    If none of photometric / FDA / geometry is drawn the switches are redrawn (patches alone may not fit anywhere).
    Scalars are drawn in a fixed order after the switches."""
    pr = PROFILES[profile]
    nv = len(pr["views"])
    r = np.random.default_rng([v, k, zlib.crc32(task.encode()), pr["seed0"]])
    light = v == 1
    while True:
        f = {"photo": bool(r.random() < .9), "fda": bool(r.random() < .5),
             "patch": [bool(r.random() < q) for q in (.6, .2, .2)[:nv]], "geo": bool(r.random() < .4)}
        if light:
            f["patch"], f["geo"] = [False] * nv, False
        if f["photo"] or f["fda"] or f["geo"]:
            break
    a, hh = (.175, .02) if light else (.35, .04)
    glo, ghi = (.866, 1.140) if light else (.75, 1.3)
    ph = {"gain": r.uniform(glo, ghi, 3).tolist(), "bright": 1 + r.uniform(-a, a), "contrast": 1 + r.uniform(-a, a),
          "sat": 1 + r.uniform(-a, a), "hue": r.uniform(-hh, hh), "gamma": r.uniform(glo, ghi)}
    on = bool(r.random() < .35)
    kind = ("blur", "haze", "noise")[int(r.integers(3))]
    ph.update(optic=kind if on else None, blur=r.uniform(.5, 1.25 if light else 2.5), haze=r.uniform(.1, .25 if light else .45),
              haze_A=r.uniform(.75, 1.0, 3).tolist(), noise=r.uniform(.01, .03 if light else .06), noise_seed=r.integers(2 ** 31, size=nv).tolist())
    fd = {"L": r.uniform(.05, .15), "beta": r.uniform(.15, .3 if light else .5), "tex_seed": int(r.integers(2 ** 31)),
          "shadow": bool((not light) and r.random() < .3), "shadow_s": r.uniform(.15, .4),
          "shadow_grid": r.integers(4, 7, nv).tolist(), "shadow_seed": r.integers(2 ** 31, size=nv).tolist()}
    pa = {"n": [int(r.integers(2, 7))] + [int(r.integers(1, 3)) for _ in range(nv - 1)], "seed": r.integers(2 ** 31, size=nv).tolist()}
    ge = {"scale": r.uniform(.92, 1.0), "ratio": float(np.exp(r.uniform(np.log(.95), np.log(1.05)))), "t": r.uniform(-.03, .03, 2).tolist(),
          "rot": r.uniform(-2.5, 2.5)}
    if pr["wrist_geo"]:
        ge["wt"] = r.uniform(-.015, .015, (nv - 1, 2)).tolist()
    P = {"task": task, "k": int(k), "v": int(v)}
    if pr["demo_key"]:
        P["demo"] = int(1000 * v + k)
    P.update(flags=f, photo=ph, fda=fd, patch=pa, geo=ge)
    return json.loads(json.dumps(P, default=float))


# ---------------- augmentation (whole episode at once; parameters broadcast to all frames) ----------------
def _yiq_hue(h):  # hue rotation by h turns in YIQ space -> 3x3 matrix (RGB -> RGB)
    fw = np.array([[.299, .587, .114], [.596, -.274, -.322], [.211, -.523, .312]])
    bw = np.linalg.inv(fw)
    c, s = np.cos(2 * np.pi * h), np.sin(2 * np.pi * h)
    return bw @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ fw


def _gauss1d(sig):
    import torch
    rad = int(np.ceil(3 * sig))
    x = torch.arange(-rad, rad + 1, dtype=torch.float32)
    k = torch.exp(-x ** 2 / (2 * sig ** 2))
    return k / k.sum()


def _blur(y, sig):  # separable Gaussian blur, reflect padding; y (T,3,H,W)
    import torch.nn.functional as F
    k = _gauss1d(sig).to(y.device)
    rad = (len(k) - 1) // 2
    y = F.conv2d(F.pad(y, (rad, rad, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).expand(3, 1, 1, -1), groups=3)
    return F.conv2d(F.pad(y, (0, 0, rad, rad), mode="reflect"), k.view(1, 1, -1, 1).expand(3, 1, -1, 1), groups=3)


def gray(y):
    return .299 * y[:, 0:1] + .587 * y[:, 1:2] + .114 * y[:, 2:3]


class Ep:
    """One view of one clean episode: per-pixel temporal std (only used to find static regions for patches) and frame 0
    (reference for FDA gains, contrast centre and patch brightness). Nothing after frame 0 is read otherwise."""

    def __init__(s, x):  # x uint8 (T,H,W,3)
        import torch
        y = x.permute(0, 3, 1, 2).float() / 255
        g = gray(y)[:, 0]
        s.std = g.std(0, unbiased=False) if len(g) > 1 else torch.zeros_like(g[0])
        s.x0 = x[:1]  # uint8 (1,H,W,3)


def resolve(P, vi, ep, bank, dev, profile):
    """Parameters + statistics of this view -> tensors used by apply (dict R). vi: view index (0 = head).
    Patch positions depend on the clean episode's temporal std (random numbers come from this view's seed in P)."""
    import torch
    import torch.nn.functional as F
    pr = PROFILES[profile]
    f, ph, fd, ge = P["flags"], P["photo"], P["fda"], P["geo"]
    R = {"patch": None, "theta": None, "fda": None, "shadow": None, "photo": None, "optic": None, "placed": 0, "boxes": []}
    if f["patch"][vi] and P["patch"]["n"][vi] > 0:
        R.update(place(P, vi, ep, bank, dev, profile))
    if f["geo"] and (vi == 0 or pr["wrist_geo"]):
        if vi == 0:
            cw, ch = min(1.0, np.sqrt(ge["scale"] * ge["ratio"])), min(1.0, np.sqrt(ge["scale"] / ge["ratio"]))
            th = np.deg2rad(ge["rot"])
            A = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ np.diag([cw, ch])
            b = 2 * np.array(ge["t"])
        else:
            A, b = np.eye(2), 2 * np.array(ge["wt"][vi - 1])
        R["theta"] = torch.tensor(np.concatenate([A, b[:, None]], 1), dtype=torch.float32, device=dev)[None]
    if f["fda"]:
        # FDA: reference R0 = frame 0 of this view after patches / geometry; inside the low-frequency window (|kx|, |ky| <= h,
        # h = round(L * 256 / 2), DC included, symmetric) the per-frequency gain G = clip(((1 - beta)|F(R0)| + beta|F(texture)|) / |F(R0)|),
        # outside G = 1; every frame Y_t = IFFT(FFT(X_t) * G): each frame keeps its own phase, time invariant, no future frames.
        tex = torch.from_numpy(texture(np.random.default_rng(fd["tex_seed"]), H, W)).to(dev).permute(2, 0, 1).float() / 255
        h = max(1, int(round(fd["L"] * H / 2)))
        k = (torch.fft.fftfreq(H, device=dev) * H).round().abs()
        win = (k[:, None] <= h) & (k[None, :] <= h)
        r0 = apply(ep.x0, R, out_float=True, upto="fda")[0]
        a0 = torch.fft.fft2(r0).abs()
        g = (((1 - fd["beta"]) * a0 + fd["beta"] * torch.fft.fft2(tex).abs()) / a0.clamp_min(1e-6)).clamp(*FDA_CLIP)
        R["fda"] = torch.where(win, g, torch.ones_like(g))  # (3,H,W) real gain, symmetric about the origin -> real output
        if fd["shadow"]:
            g = int(fd["shadow_grid"][vi])
            q = torch.from_numpy(np.random.default_rng(fd["shadow_seed"][vi]).random((1, 1, g, g))).float().to(dev)
            q = F.interpolate(q, size=(H, W), mode="bicubic", align_corners=True)[0, 0]
            q = (q - q.min()) / (q.max() - q.min()).clamp_min(1e-6)
            R["shadow"] = 1 - fd["shadow_s"] * q
    if f["photo"]:
        R["photo"] = {"gain": torch.tensor(ph["gain"], dtype=torch.float32, device=dev).view(1, 3, 1, 1), "bright": ph["bright"],
                      "contrast": ph["contrast"], "sat": ph["sat"], "gamma": ph["gamma"],
                      "hue": torch.tensor(_yiq_hue(ph["hue"]), dtype=torch.float32, device=dev),
                      "m": None}
        # contrast centre: grey mean of frame 0 up to (not including) the contrast step; one constant per episode
        R["photo"]["m"] = float(gray(apply(ep.x0, R, out_float=True, upto="contrast")).mean())
        if ph["optic"] == "blur":
            R["optic"] = ("blur", ph["blur"])
        elif ph["optic"] == "haze":
            R["optic"] = ("haze", ph["haze"], torch.tensor(ph["haze_A"], dtype=torch.float32, device=dev).view(1, 3, 1, 1))
        elif ph["optic"] == "noise":
            n = np.random.default_rng(ph["noise_seed"][vi]).standard_normal((1, 3, H, W)).astype(np.float32)
            R["optic"] = ("noise", ph["noise"] * torch.from_numpy(n).to(dev))
    return R


def place(P, vi, ep, bank, dev, profile):
    """Static-region patches: pixels whose grey temporal std over the clean episode exceeds 3/255 are "moving"; the moving
    region dilated (head 16 px, wrist 8 px) is excluded. Each patch covers 1-4 pct of the image, aspect ratio log-uniform in
    [.6, 1.6], lies fully inside the free region and does not overlap other patches; on wrist views a patch must touch the
    image border and avoid the gripper region. Fill (1:1): a random crop of a clean frame of another task (same view type) or
    a procedural texture inside a random 4-7-gon; Gaussian feathering; multiplicative brightness match to frame 0 underneath."""
    import cv2
    import torch
    import torch.nn.functional as F
    pr = PROFILES[profile]
    r = np.random.default_rng(P["patch"]["seed"][vi])
    rad = 16 if vi == 0 else 8
    mov = (ep.std > 3 / 255).float()[None, None]
    mov = F.max_pool2d(mov, 2 * rad + 1, 1, rad)[0, 0].cpu().numpy() > 0
    occ = mov.copy()
    if vi > 0:
        kind_, g_ = pr["grip"]
        if kind_ == "box":
            x0, x1, y0 = int(g_[0] * W), int(g_[1] * W), int(g_[2] * H)
            occ[y0:, x0:x1] = True
        else:
            occ[int(g_ * H):, :] = True
    lum = (ep.x0[0].float() / 255).cpu().numpy() @ np.array([.299, .587, .114])  # brightness of frame 0
    canvas, alpha, boxes = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.float32), []
    bk = bank["head" if vi == 0 else "wrist"]
    for _ in range(P["patch"]["n"][vi]):
        a, rho = r.uniform(.01, .04), float(np.exp(r.uniform(np.log(.6), np.log(1.6))))
        w, h = int(np.clip(round(np.sqrt(a * rho) * W), 8, W - 1)), int(np.clip(round(np.sqrt(a / rho) * H), 8, H - 1))
        use_crop, sub = bool(r.random() < .5), int(r.integers(2 ** 31))
        ii = np.pad(occ.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        s = ii[h:, w:] - ii[:-h, w:] - ii[h:, :-w] + ii[:-h, :-w]  # (H-h+1, W-w+1): occupied pixels in the box with top-left (y, x)
        ok = s == 0
        if vi > 0:  # wrist: only boxes touching the image border
            e = np.zeros_like(ok)
            e[0, :] = e[-1, :] = e[:, 0] = e[:, -1] = True
            ok &= e
        cand = np.flatnonzero(ok)
        if not len(cand):
            continue
        rs = np.random.default_rng(sub)
        y0, x0 = divmod(int(cand[rs.integers(len(cand))]), ok.shape[1])
        sig = max(1.0, .08 * min(h, w))
        if use_crop:  # random crop of a clean frame of another task
            j = rs.choice(np.flatnonzero(bk["task"] != P["_tid"]))
            fr = bk["img"][j]
            cy, cx = int(rs.integers(0, H - h + 1)), int(rs.integers(0, W - w + 1))
            rgb = fr[cy:cy + h, cx:cx + w].astype(np.float32) / 255
            m = np.zeros((h, w), np.float32)
            ins = int(np.ceil(2 * sig))
            m[ins:h - ins, ins:w - ins] = 1
        else:  # procedural texture inside a polygon
            rgb = texture(np.random.default_rng(int(rs.integers(2 ** 31))), h, w).astype(np.float32) / 255
            n = int(rs.integers(4, 8))
            ang = np.sort(rs.uniform(0, 2 * np.pi, n))
            rr = rs.uniform(.35, .5, n) * min(h, w)
            pts = np.stack([w / 2 + rr * np.cos(ang), h / 2 + rr * np.sin(ang)], 1).round().astype(np.int32)
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [pts], 1)
            m = m.astype(np.float32)
        m = cv2.GaussianBlur(m, (0, 0), sig)
        if m.sum() < 1:
            continue
        pl = float((rgb @ np.array([.299, .587, .114]) * m).sum() / m.sum())
        rl = float(lum[y0:y0 + h, x0:x0 + w].mean())
        rgb = np.clip(rgb * np.clip(rl / max(pl, 1e-3), .7, 1.3), 0, 1)
        canvas[y0:y0 + h, x0:x0 + w] += m[..., None] * rgb
        alpha[y0:y0 + h, x0:x0 + w] += m
        occ[y0:y0 + h, x0:x0 + w] = True
        boxes.append([int(x0), int(y0), int(w), int(h), int(use_crop)])
    if not boxes:
        return {"placed": 0, "boxes": []}
    t = lambda z: torch.from_numpy(np.ascontiguousarray(z)).to(dev)
    return {"patch": (t(alpha)[None, None], t(canvas.transpose(2, 0, 1))[None]), "placed": len(boxes), "boxes": boxes}


def apply(x, R, out_float=False, upto=None):
    """x uint8 (T,H,W,3) -> uint8 (T,H,W,3). Order: patches -> geometry -> FDA / shadow -> photometric -> optics -> clip + quantise.
    Frames are independent (only the episode constants in R are used). upto = "fda" / "contrast": stop before that step and
    return float (resolve uses it on frame 0 for the FDA reference and the contrast centre)."""
    import torch
    import torch.nn.functional as F
    y = x.permute(0, 3, 1, 2).float() / 255
    T = len(y)
    if R["patch"] is not None:
        al, cv = R["patch"]
        y = y * (1 - al) + cv
    if R["theta"] is not None:
        g = F.affine_grid(R["theta"].expand(T, 2, 3), list(y.shape), align_corners=False)
        y = F.grid_sample(y, g, mode="bilinear", padding_mode="border", align_corners=False)
    if upto == "fda":
        return y
    if R["fda"] is not None:  # the same low-frequency gain on every frame (see resolve)
        y = torch.fft.ifft2(torch.fft.fft2(y) * R["fda"]).real.clamp(0, 1)
    if R["shadow"] is not None:
        y = y * R["shadow"]
    p = R["photo"]
    if p is not None:
        y = (y * p["gain"] * p["bright"]).clamp(0, 1)
        if upto == "contrast":
            return y
        y = (p["contrast"] * y + (1 - p["contrast"]) * p["m"]).clamp(0, 1)
        y = (p["sat"] * y + (1 - p["sat"]) * gray(y)).clamp(0, 1)
        y = torch.einsum("ij,tjhw->tihw", p["hue"], y).clamp(0, 1)
        y = y.pow(p["gamma"])
    o = R["optic"]
    if o is not None:
        if o[0] == "blur":
            y = _blur(y, o[1])
        elif o[0] == "haze":
            y = (1 - o[1]) * y + o[1] * o[2]
        else:
            y = y + o[1]
    y = y.clamp(0, 1)
    if out_float:
        return y
    return (y * 255).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous()


def augment(xs, P, tid, eps, bank, dev, profile):
    """All views of one augmented copy: xs / eps per view (frames uint8 (T,H,W,3) and Ep statistics) -> (frames per view, record)."""
    P = dict(P, _tid=tid)
    out, rec = [], {"placed": [], "boxes": []}
    for vi in range(len(PROFILES[profile]["views"])):
        R = resolve(P, vi, eps[vi], bank, dev, profile)
        rec["placed"].append(R["placed"]), rec["boxes"].append(R["boxes"])
        out.append(apply(xs[vi], R))
    return out, rec


# ---------------- procedural textures (FDA amplitude source and patch fill): fractal noise, stripes, checker / brick, wood / marble,
# blobs; random 2-3 colour palette, grain ----------------
def _noise2d(r, h, w, oct0=4, n_oct=5):  # fractal noise in [0, 1], h x w
    from scipy.ndimage import zoom
    out, amp = np.zeros((h, w)), 1.0
    for o in range(n_oct):
        g = oct0 * 2 ** o
        out += amp * zoom(r.random((g + 1, g + 1)), (h / (g + 1), w / (g + 1)), order=1)[:h, :w]
        amp *= 0.5
    out -= out.min()
    return out / max(out.max(), 1e-6)


def texture(r, h, w):  # procedural texture uint8 (h, w, 3): generated at <= 512^2, then tiled
    hs, ws = min(h, 512), min(w, 512)
    y, x = np.mgrid[0:hs, 0:ws] / max(hs, ws)
    kind = r.integers(5)
    if kind == 0:
        t = _noise2d(r, hs, ws, int(r.integers(2, 8)))
    elif kind == 1:  # stripes
        a, f = r.uniform(0, np.pi), r.uniform(4, 40)
        t = 0.5 + 0.5 * np.sin(2 * np.pi * f * (x * np.cos(a) + y * np.sin(a)) + 3 * _noise2d(r, hs, ws, 3, 3) * r.random())
    elif kind == 2:  # checker / brick
        n = r.integers(3, 24)
        t = ((np.floor(x * n) + np.floor(y * n * r.uniform(0.5, 2))) % 2).astype(float)
    elif kind == 3:  # wood / marble
        t = 0.5 + 0.5 * np.sin(r.uniform(10, 60) * (x + r.uniform(0.5, 4) * _noise2d(r, hs, ws, 2, 4)))
    else:  # blobs
        t = (_noise2d(r, hs, ws, int(r.integers(3, 10))) > r.uniform(0.3, 0.7)).astype(float)
    pal = r.random((int(r.integers(2, 4)), 3))
    k = t * (len(pal) - 1)
    lo = np.floor(k).astype(int).clip(0, len(pal) - 2)
    c = pal[lo] * (1 - (k - lo))[..., None] + pal[lo + 1] * (k - lo)[..., None]
    c = (c + r.uniform(0, 0.15) * (r.random((hs, ws, 1)) - 0.5)).clip(0, 1)  # grain
    c = np.tile(c, (-(-h // hs), -(-w // ws), 1))[:h, :w]
    return (c * 255).astype(np.uint8)
