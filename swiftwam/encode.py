"""Frozen features for frames and instructions (layout: docs/DATA.md, "Root format").

Images -> DINOv2-S (facebook/dinov2-small, ViT-S/14, frames resized to 224^2) or DINOv3-S
(facebook/dinov3-vits16-pretrain-lvd1689m, ViT-S/16, 256^2): outputs of blocks 3/6/9/12 *before* the final norm,
averaged, CLS / register tokens dropped -> 16x16x384 fp16 grid per frame, written to a memmap in global frame order.
Instructions -> Flan-T5 encoder last hidden states, padded to --text_maxlen tokens (padding zeroed) + mask.

Weights are loaded from $SWIFTWAM_WEIGHTS/<HF id> when that directory exists, else from the Hugging Face hub by id (set
HF_ENDPOINT for a mirror).

  # main camera (rgb) and extra camera streams (LIBERO wrist / RoboTwin wl, wr) -> feats/<encoder>[_<key>]
  python -m swiftwam.encode --data D --encoder dinov2_vits14 --img 224 --alloc [--key wrist]
  python -m swiftwam.encode --data D --encoder dinov2_vits14 [--key wrist] [--shard i --nshard n]
  # multi-view root read by the WM (head + context-only views), e.g. dinov2_vits14hwf = head + left / right wrist
  python -m swiftwam.encode --data D --encoder dinov2_vits14 --views wl,wr --view_name hwf [--mmap_parts]
  # instruction tables -> text/<model>[_<tag>].pt
  python -m swiftwam.encode --data D --text --text_model google/flan-t5-large --text_maxlen 64 [--para_file P --tag augllm64]
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet statistics (both DINO checkpoints)
WEIGHTS = Path(os.environ.get("SWIFTWAM_WEIGHTS", "weights"))  # local weights: <WEIGHTS>/<HF id>


def src(hf):  # HF id -> local directory if present, else the id itself (hub download)
    return str(WEIGHTS / hf) if (WEIGHTS / hf).is_dir() else hf


def load_dinov3(hf, layers, img, dev):
    """HF DINOv3ViTModel -> fwd(uint8 (B, H, W, 3)) -> (B, g*g, D) fp16: mean of the listed block outputs (before the
    final norm), patch tokens only.  Frames are resized (bilinear, antialias) to img^2 if needed."""
    from transformers import AutoModel
    m = AutoModel.from_pretrained(src(hf), attn_implementation="sdpa").float().to(dev).eval()
    blocks = m.layer if hasattr(m, "layer") else m.model.layer  # module paths differ across transformers versions
    blocks, L = blocks[: max(layers)], set(layers)
    npre = 1 + m.config.num_register_tokens  # sequence = [CLS, registers, patches]
    rope = m.rope_embeddings if hasattr(m, "rope_embeddings") else m.rotary_emb  # (4.56 / 4.57) vs (5.x)
    pos = rope(torch.zeros(1, 3, img, img, device=dev))  # RoPE depends only on the resolution
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1) * 255
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1) * 255

    def fwd(x):
        x = x.permute(0, 3, 1, 2).float()
        if x.shape[-2:] != (img, img):
            x = F.interpolate(x, size=(img, img), mode="bilinear", antialias=True, align_corners=False)
        h, acc = m.embeddings((x - mean) / std), 0
        for i, blk in enumerate(blocks, 1):
            h = blk(h, position_embeddings=pos)
            if i in L:
                acc = acc + h[:, npre:].float()
        return (acc / len(L)).half()
    return fwd


def load_dinov2(hf, layers, img, dev):
    """HF Dinov2Model, same recipe as load_dinov3: whole frame resized to img^2 (224 for ViT-S/14 -> 16x16, no center
    crop), ImageNet statistics, mean of the listed block outputs before the final norm, CLS dropped."""
    from transformers import AutoModel
    m = AutoModel.from_pretrained(src(hf), attn_implementation="sdpa").float().to(dev).eval()
    blocks, L = m.encoder.layer[: max(layers)], set(layers)
    npre = 1 + (getattr(m.config, "num_register_tokens", 0) or 0)
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1) * 255
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1) * 255

    def fwd(x):
        x = x.permute(0, 3, 1, 2).float()
        if x.shape[-2:] != (img, img):
            x = F.interpolate(x, size=(img, img), mode="bilinear", antialias=True, align_corners=False)
        h, acc = m.embeddings((x - mean) / std), 0
        for i, blk in enumerate(blocks, 1):
            h = blk(h)
            h = h[0] if isinstance(h, tuple) else h  # blocks return a tuple or a tensor depending on the version
            if i in L:
                acc = acc + h[:, npre:].float()
        return (acc / len(L)).half()
    return fwd


ENCODERS = {  # name -> (HF id, loader); loader(hf, layers, img, dev) -> fwd(uint8 frames) -> patch features
    "dinov3_vits16": ("facebook/dinov3-vits16-pretrain-lvd1689m", load_dinov3),  # --img 256
    "dinov2_vits14": ("facebook/dinov2-small", load_dinov2),  # --img 224
}


def alloc(a, root, out):
    from transformers import AutoConfig
    hf = ENCODERS[a.encoder][0]
    if src(hf) == hf:
        from huggingface_hub import snapshot_download
        snapshot_download(hf, allow_patterns=["*.json", "*.safetensors"])  # download once before several shards start
    cfg = AutoConfig.from_pretrained(src(hf))
    layers = [int(s) for s in a.layers.split(",")]
    assert all(1 <= l <= cfg.num_hidden_layers for l in layers), layers
    assert a.img % cfg.patch_size == 0, (a.img, cfg.patch_size)
    idx = np.load(root / "meta/index.npz")
    st, ln = idx["demo_start"], idx["demo_len"]
    assert (st == np.concatenate([[0], np.cumsum(ln)[:-1]])).all(), "demo_start / demo_len are not contiguous"
    N, g, D = int(ln.sum()), a.img // cfg.patch_size, cfg.hidden_size
    f = out / "feats.npy"
    if f.exists():
        raise SystemExit(f"{out} already has features; delete them by hand to re-allocate")
    out.mkdir(parents=True, exist_ok=True)
    for d in out.glob("done_*.txt"):  # stale completion records
        d.unlink()
    np.lib.format.open_memmap(f, mode="w+", dtype=np.float16, shape=(N, g * g, D)).flush()
    info = {"encoder": a.encoder, "layers": layers, "grid": [g, g], "dim": D, "img": a.img}
    (out / "info.json").write_text(json.dumps(info))
    print(f"alloc {f} {(N, g * g, D)} {N * g * g * D * 2 / 1e9:.1f} GB  {info}")


class Groups(Dataset):  # one item = several whole demos, about bs frames
    def __init__(s, groups, paths, ln, key="rgb", rd=None): s.groups, s.paths, s.ln, s.key, s.rd = groups, paths, ln, key, rd
    def __len__(s): return len(s.groups)

    def __getitem__(s, g):
        xs = []
        for i in s.groups[g]:
            if s.rd is not None:  # decode frames straight from the source file (--src_h5)
                x = s.rd(s.paths[i], s.key)
            else:
                with np.load(s.paths[i]) as z:
                    x = z[s.key]
            assert len(x) == s.ln[i], (str(s.paths[i]), x.shape, int(s.ln[i]))
            xs.append(x)
        return g, torch.from_numpy(np.concatenate(xs))


def encode(a, root, out):
    info = json.loads((out / "info.json").read_text())  # layers / resolution as allocated
    tasks = json.loads((root / "meta/tasks.json").read_text())
    idx = np.load(root / "meta/index.npz")
    st, ln = idx["demo_start"], idx["demo_len"]
    paths = [root / "render" / tasks[t]["suite"] / tasks[t]["task"] / f"demo_{d:03d}.npz"
             for t, d in zip(idx["task_id"], idx["demo"])]
    rd = None
    if a.src_h5:  # meta/src_h5.json: the source HDF5 of every demo (RoboTwin), frames subsampled by stride and resized
        from functools import partial
        from .render_robotwin import read_frames
        sh = json.loads((root / "meta/src_h5.json").read_text())
        paths, rd = sh["paths"], partial(read_frames, stride=sh["stride"], img=sh["img"])
        assert len(paths) == len(st), (len(paths), len(st))
    done = {int(s) for f in out.glob("done_*.txt") for s in f.read_text().split()}  # completion records of all shards
    todo = [i for i in range(len(st)) if i % a.nshard == a.shard and i not in done]
    total = int(ln[todo].sum()) if todo else 0
    print(f"[shard {a.shard}/{a.nshard}] {len(todo)} demos / {total} frames to do, {len(done)} demos done")
    if not todo:
        return
    groups = [[]]
    for i in todo:  # greedy packing into groups of <= bs frames
        if groups[-1] and ln[groups[-1]].sum() + ln[i] > a.bs:
            groups.append([])
        groups[-1].append(i)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    hf, load = ENCODERS[info["encoder"]]
    fwd = load(hf, info["layers"], info["img"], dev)
    if a.compile:
        fwd = torch.compile(fwd)

    def run(x):  # pad to a fixed batch when compiled (no recompilation)
        n = len(x)
        if a.compile and n < a.bs:
            x = torch.cat([x, x.new_zeros(a.bs - n, *x.shape[1:])])
        return fwd(x)[:n]

    mm = np.load(out / "feats.npy", mmap_mode="r+")
    assert mm.shape == (int(ln.sum()), info["grid"][0] * info["grid"][1], info["dim"]), mm.shape
    dl = DataLoader(Groups(groups, paths, ln, a.key, rd), batch_size=None, num_workers=a.workers,
                    pin_memory=dev == "cuda", prefetch_factor=4 if a.workers > 0 else None)
    t0, nf = time.time(), 0
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"), \
            open(out / f"done_{a.shard}of{a.nshard}.txt", "a") as fd:
        for k, (g, x) in enumerate(dl):
            x = x.to(dev, non_blocking=True)
            y = torch.cat([run(x[s:s + a.bs]) for s in range(0, len(x), a.bs)])
            assert torch.isfinite(y).all(), f"group {g}: non-finite features"
            if k == 0:
                yf = y.float()
                print(f"  feature stats mean {yf.mean():.3f} std {yf.std():.3f} absmax {yf.abs().max():.1f}")
            y, o = y.cpu().numpy(), 0
            for i in groups[g]:
                mm[st[i]:st[i] + ln[i]] = y[o:o + ln[i]]
                o += ln[i]
            fd.write("".join(f"{i}\n" for i in groups[g]))
            fd.flush()
            nf += len(y)
            if k % 50 == 0 or k == len(groups) - 1:
                print(f"[shard {a.shard}] {nf}/{total} frames  {nf / (time.time() - t0):.0f} fps")
    mm.flush()
    print(f"[shard {a.shard}] done")


def views(a, root):
    """Multi-view root feats/<encoder><view_name>/info.json: the main-camera store first, then feats/<encoder>_<key> for
    each key of --views (same frame order, same encoder).  The WM predicts the first view's tokens (train --tgt_tok) and
    reads the others as context only; data.Feats concatenates the views along tokens.
    --mmap_parts also marks every view as a one-shard store (part_000.npy -> feats.npy, info.json "parts"), which
    SWIFTWAM_FEATS_MMAP=1 reads on demand instead of loading the whole root into memory.
    Stores with completion records (done_*.txt of the frame encoding) must be complete."""
    inf = json.loads((root / f"feats/{a.encoder}/info.json").read_text())
    vs = [a.encoder] + [f"{a.encoder}_{k}" for k in a.views.split(",")]
    nd = len(np.load(root / "meta/index.npz")["demo_len"])
    for v in vs:
        d = root / f"feats/{v}"
        vi = json.loads((d / "info.json").read_text())
        assert all(vi[k] == inf[k] for k in ("encoder", "layers", "dim")), (v, vi, inf)
        done = {int(x) for f in d.glob("done_*.txt") for x in f.read_text().split()}
        assert not done or len(done) == nd, f"{d}: {len(done)} / {nd} demos encoded"
        if a.mmap_parts and "parts" not in vi:
            if not os.path.lexists(d / "part_000.npy"):
                os.symlink("feats.npy", d / "part_000.npy")
            vi["parts"] = [[0, nd, 0, len(np.load(d / "feats.npy", mmap_mode="r"))]]
            vi.setdefault("base", vi["encoder"])
            (d / "info.json").write_text(json.dumps(vi))
    out = root / f"feats/{a.encoder}{a.view_name}"
    out.mkdir(parents=True, exist_ok=True)
    h = {k: inf[k] for k in ("encoder", "layers", "grid", "dim", "img") if k in inf}
    h.update(base=a.encoder, views=vs)
    (out / "info.json").write_text(json.dumps(h))
    print(out, h)


def text_encoder(hf, dev, maxlen):
    """-> embed(langs) -> (emb fp16 (n, L, Dt) with padding zeroed, mask bool (n, L), number of truncated strings).
    Also used by Policy.text_row to encode new instructions exactly like the training tables."""
    from transformers import AutoTokenizer, T5EncoderModel
    tok = AutoTokenizer.from_pretrained(src(hf))
    m = T5EncoderModel.from_pretrained(src(hf)).float().to(dev).eval()

    @torch.inference_mode()
    def embed(langs):
        b = tok(langs, padding="max_length", max_length=maxlen, truncation=True, return_tensors="pt").to(dev)
        ntr = sum(len(ids) > maxlen for ids in tok(langs).input_ids)
        emb, mask = m(input_ids=b.input_ids, attention_mask=b.attention_mask).last_hidden_state, b.attention_mask.bool()
        return (emb * mask[..., None]).half(), mask, ntr
    return embed


def text(a, root):
    """text/<model>.pt = {"emb" (n_task, L, Dt), "mask" (n_task, L)} from meta/tasks.json "language".
    --para_file {task: [paraphrases]}: table (n_task, P, L, Dt), row 0 = original instruction, then the lower-cased
    paraphrases, padded with row 0 -> text/<model>_<tag>.pt (tag default "aug").
    --per_demo_aug P (RoboTwin): per-episode tables (meta/langs_aug.json = {"rows": [[instr...]], "demo_row"}), at most P columns.
    --tag without a table option names a plain table text/<model>_<tag>.pt."""
    hf = a.text_model
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tasks = json.loads((root / "meta/tasks.json").read_text())
    langs = [t["language"] for t in tasks]
    if a.para_file:
        pa = json.loads(Path(a.para_file).read_text())
        rows = [[t["language"]] + [x.lower() for x in pa.get(t["task"], [])] for t in tasks]
        P = max(map(len, rows))
        langs = [r[i] if i < len(r) else r[0] for r in rows for i in range(P)]
    extra = {}
    if a.per_demo_aug:
        la = json.loads((root / "meta/langs_aug.json").read_text())
        P = min(a.per_demo_aug, max(map(len, la["rows"])))
        langs = [r[i] if i < len(r) else r[0] for r in la["rows"] for i in range(P)]
        extra = {"demo_row": torch.tensor(la["demo_row"], dtype=torch.int32)}
    embed = text_encoder(hf, dev, a.text_maxlen)
    out = [embed(langs[i:i + 2048]) for i in range(0, len(langs), 2048)]  # chunks (per-episode tables can be large)
    emb, mask, ntr = torch.cat([o[0].cpu() for o in out]), torch.cat([o[1].cpu() for o in out]), sum(o[2] for o in out)
    if a.para_file:
        emb, mask = emb.view(len(tasks), P, *emb.shape[1:]), mask.view(len(tasks), P, -1)
    if a.per_demo_aug:
        emb, mask = emb.view(len(la["rows"]), P, *emb.shape[1:]), mask.view(len(la["rows"]), P, -1)
    sfx = "_" + (a.tag or "aug") if a.para_file or a.per_demo_aug else "_" + a.tag if a.tag else ""
    f = root / "text" / f"{hf.split('/')[-1]}{sfx}.pt"
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"emb": emb.cpu(), "mask": mask.cpu(), **extra}, f)
    print(f"text {f} emb {tuple(emb.shape)}, {ntr} truncated, longest {int(mask.flatten(0, -2).sum(1).max())} tokens")


def main():
    p = argparse.ArgumentParser(description="Encode frames / instructions with frozen encoders.")
    a = p.add_argument
    a("--data", default="data"); a("--encoder", default="dinov3_vits16", choices=list(ENCODERS))
    a("--layers", default="3,6,9,12", help="--alloc: blocks whose outputs are averaged")
    a("--img", type=int, default=256, help="--alloc: input resolution (224 for dinov2_vits14)")
    a("--alloc", action="store_true", help="create feats/<...>/feats.npy (memmap) and info.json")
    a("--key", default="rgb", help="image key in the render npz: rgb (main camera) or e.g. wrist / wl / wr -> feats/<encoder>_<key>")
    a("--src_h5", action="store_true", help="decode frames from the source HDF5 files listed in meta/src_h5.json (RoboTwin)")
    a("--shard", type=int, default=0); a("--nshard", type=int, default=1)
    a("--bs", type=int, default=512); a("--workers", type=int, default=12); a("--compile", action="store_true")
    a("--views", default="", help="write a multi-view root: comma-separated extra stores feats/<encoder>_<key> after the main one")
    a("--view_name", default="", help="--views: suffix of the multi-view directory feats/<encoder><name> (e.g. hwf, xw)")
    a("--mmap_parts", action="store_true", help="--views: also make every view a one-shard store readable with SWIFTWAM_FEATS_MMAP=1")
    a("--text", action="store_true", help="encode the instruction tables instead of frames")
    a("--text_model", default="google/flan-t5-large", help="--text: T5 text encoder; output text/<model name>[_<tag>].pt")
    a("--text_maxlen", type=int, default=64, help="--text: token limit")
    a("--para_file", default="", help="--text: {task: [paraphrases]} -> paraphrase table text/<model>_<tag>.pt")
    a("--tag", default="", help="--text: output suffix (default aug for --para_file / --per_demo_aug)")
    a("--per_demo_aug", type=int, default=0, help="--text: per-episode tables (meta/langs_aug.json, RoboTwin) with at most this many columns")
    a = p.parse_args()
    root = Path(a.data)
    out = root / "feats" / (a.encoder + ("" if a.key == "rgb" else "_" + a.key))
    if a.views:
        views(a, root)
    elif a.alloc:
        alloc(a, root, out)
    elif a.text:
        text(a, root)
    else:
        encode(a, root, out)


if __name__ == "__main__":
    main()
