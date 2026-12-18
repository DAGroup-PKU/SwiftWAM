# Data: from demonstrations to feature roots

SwiftWAM trains on *feature roots*: frozen per-frame visual features plus metadata, instruction tables and action files. This page describes the format and the two ready-made pipelines (`scripts/data_robotwin.sh`, `scripts/data_libero.sh`). For another robot or dataset, produce a root in the same format (last section).

## Root format

```
<root>/meta/tasks.json        [{"suite", "task", "language"}, ...]          list index = task_id
<root>/meta/index.npz         demo_start int64, demo_len int64, task_id int32, demo int32, split int8 (0 train, 1 val)
                              augmented copies: RoboTwin roots number copy v of clean demo d as demo 1000 v + d;
                              LIBERO 2D roots keep the demo id and add aug int8 (1 = augmented copy) and clean_row int64
<root>/meta/actions.npy       float32 (N, adim)   action at every stored frame, global frame order (demo after demo)
<root>/meta/states/<key>.npy  float32 (N, d)      low-dimensional observations (proprioception for the IDM, e.g. qpos)
<root>/h5/<suite>/<task>_demo.hdf5   data/demo_<id>/actions: every action at the full control rate (the IDM's targets)
<root>/feats/<enc>/           feats.npy float16 (N, 256, 384): 16 x 16 patch grid per frame (CLS / registers dropped)
                              info.json {"encoder", "layers", "grid": [16, 16], "dim": 384, "img"}
                              sharded form: part_000.npy, ... + info "parts": [[demo0, demo1, frame0, frame1], ...]
<root>/feats/<enc>_<view>/    the same for another camera (RoboTwin wl / wr, LIBERO wrist), same frame order
<root>/feats/<enc><name>/     multi-view root: info.json with "views": [<enc>, <enc>_<view>, ...]; the views are concatenated
                              along tokens (hwf = head + both wrists, xw = head + wrist). SWIFTWAM_FEATS_MMAP=1 reads them on demand.
<root>/text/<name>.pt         {"emb": float16 (n, L, 1024) or (n, P, L, 1024) with paraphrase columns, "mask": bool,
                               ["demo_row": int32 (n_demo,)] for per-demo instructions}
```

- Frames are stored every second control step (one visual frame = two actions); images are 256 x 256.
- Clean / augmented pairs: the `t+0` slot (`--canon_slot`) pairs each augmented demo with the clean demo of the same task under either numbering; the separate canonicalizer (`configs/libero/canon.sh`) needs the `aug` column, and balanced sampling (`--bal`) uses it to tell clean frames from augmented ones.
- Encoders (`swiftwam/encode.py`): `dinov2_vits14` = facebook/dinov2-small on the frame resized to 224 x 224; `dinov3_vits16` = facebook/dinov3-vits16-pretrain-lvd1689m at 256 x 256. Both average the outputs of blocks 3 / 6 / 9 / 12 (before the final norm) into 16 x 16 x 384.
- Text tables: Flan-T5-Large encoder outputs, padded to 64 tokens (`encode.py --text`); with `--para_file {task: [paraphrases]}` row 0 is the original instruction and the paraphrases follow (sampled uniformly during training, which helps robustness to rephrased instructions).
- Normalisation: training computes per-channel statistics on 20,000 training frames (or reads them with `--norm_from`); two-view norm files are (512, 384): rows 0-255 head, rows 256-511 wrist.

## RoboTwin 2.0 (`scripts/data_robotwin.sh`)

Needs the RoboTwin environment at `ea8b211` (the renders use the OptiX denoiser, `RT_DENOISER=optix`), plus, for the 3D re-rendering, an asset folder `DR_ASSETS` with YCB (`ycb/meshes/<obj>/google_16k/textured.glb.orig`), Google Scanned Objects (`gso/engine/<obj>/<obj>.glb`) and DTD texture images (`dtd/**/*.jpg`).

```
ROBOTWIN_ROOT=... DATA_ROOT=... DR_ASSETS=... GPUS="0 1 2 3" bash scripts/data_robotwin.sh [stage ...]
# stages: collect sweep dr3 dr3w root text encode views clean 2d
```

1. **Clean collection** (`collect`): RoboTwin's own procedure on `demo_clean` (seeds from 0 upward, expert checked for success), the first 50 successful seeds of each of the 50 tasks (`swiftwam/datagen/lists/robotwin_tasks.txt`).
2. **3D appearance re-rendering** (`sweep`, `dr3`, `dr3w`; `swiftwam/datagen/rt_dr3.py`): every clean demo is replayed with its seed and joint path under 3 randomized appearances (table / wall textures, lights, 6-12 render-only distractors placed outside the arms' swept volume); the actions come from the replay, which follows the clean joint path.
3. **Root** (`root`): frame order task -> clean demos -> re-renders; `encode.py --src_h5` decodes, subsamples and resizes the recorded frames on the fly. Also writes `h5/`, the per-demo "seen" instruction lists and `meta/`.
4. **Text** (`text`): `flan-t5-large_seen64` (up to 4 seen instructions per demo).
5. **Features** (`encode`, `views`): DINOv2-S for the head (`rgb`) and both wrists (`wl`, `wr`), plus the multi-view root `<enc>hwf`.
6. **Clean-only root** (`clean`) and **2D-augmented root** (`2d`; `swiftwam/datagen/rt2d.py`, `aug2d.py`): the re-renderings replaced by 3 offline 2D augmentations of each clean demo (static-region patches, mild geometry, Fourier amplitude mixing / shadows, photometric and optics changes).

Roots: `robotwin/rt_3d` (clean + 3D re-rendered, 10,000 demos), `robotwin/rt_clean` (2,500), `robotwin/rt_2d` (10,000). The `t+0` canonicalization slot of `configs/robotwin/wm_stage2.sh` learns from the (re-rendered, clean) pairs of these roots.

## LIBERO (`scripts/data_libero.sh`)

Needs LIBERO (robosuite 1.4.0, MuJoCo 2.3.7, EGL rendering) and the official `*_demo.hdf5` of libero_goal / spatial / object / 10 (`LIBERO_DATASETS`).

```
LIBERO_DATASETS=... DATA_ROOT=... GPUS="0 1" bash scripts/data_libero.sh [stage ...]
# stages: render meta h5 text 2d stdview norm [synthtext]
```

1. **Render** (`render`, `meta`; `swiftwam/render_libero.py`): every demo re-rendered from its recorded simulator states, 256 x 256 agentview and eye-in-hand, every second step. 40 tasks x 50 demos; demos 45-49 are the validation split.
2. **IDM actions** (`h5`): `libero/h5/<suite>` links to the official hdf5 files.
3. **Text** (`text`): `flan-t5-large_orig64`; optional `synthtext`: `flan-t5-large_augllm64` with 109 paraphrases per task (`swiftwam/datagen/lists/libero_para_aug_llm_all.json`).
4. **2D-augmented root** (`2d`; `swiftwam/datagen/libero.py`, `aug2d.py`): the 2,000 demos followed by 4 augmented copies of each (same generator as RoboTwin, two views); features DINOv2-S, two-view root `<enc>xw`. Also the training pairs of the optional canonicalizer (`configs/libero/canon.sh`).
5. **Clean root** (`stdview`): `libero/std` = the clean rows of `libero/2d`.
6. **Norms** (`norm`): the two-view norm `feats/<enc>_wrist/norm.pt` used by `configs/libero/wm_stage2.sh`.

The released checkpoints on [Hugging Face](https://huggingface.co/Laplx/SwiftWAM) need no feature root (the policy encodes frames and instructions online). `robotwin/` was trained on `robotwin/rt_3d` as built above (DINOv2-S). `libero/` was trained on DINOv3-S features of a root with about 31k additional synthetic demonstrations and instruction paraphrases, which this pipeline does not build.

## Your own robot or dataset

What a root needs for the two training stages and the IDM:
- `meta/` (tasks with their language, the index of demos and frames, actions and the proprioception keys the IDM reads);
- `feats/<enc>` for the main camera, `feats/<enc>_<view>` for each wrist camera, and a multi-view root listing them (`encode.py --views <view,...> --view_name <name>`);
- `text/<name>.pt` (`encode.py --text`), and `h5/<suite>/<task>_demo.hdf5` with the full-rate actions;
- a few validation demos (`split` = 1): the IDM evaluates on them during training.

Then adapt a recipe: `configs/robotwin` (two wrists, joint actions) or `configs/libero` (one wrist, end-effector actions) — the encoder / text-table names are environment variables (`ENC`, `TEXT`), the IDM's camera keys and proprioception are `--wkeys` / `--proprio` (append changed flags after `--` in `scripts/launch.sh`, or copy and edit a recipe). Without clean / randomized pairs, remove `--canon_slot` and the `0` of `--tgt_offs` (`--n_fut 13`) from a copy of `configs/robotwin/wm_stage2.sh`.
