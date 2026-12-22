<p align="center">
  <img src="docs/assets/teaser_swiftwam.png" width="100%"
       alt="SwiftWAM at a glance. Top: real-time bimanual tabletop cleanup on a single RTX 4090. Bottom left: frozen visual and language encoders, a rolling multi-horizon world model and a language-blind wrist Flow-IDM. Bottom right: success rates on RoboTwin 2.0, LIBERO-Para and MIKASA-Robo-VLA hidden-cue tasks">
</p>

<h3 align="center">SwiftWAM: Rolling Multi-Horizon Latent World-Action Models from Scratch for Real-Time Manipulation</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2612.29342"><img src="https://img.shields.io/badge/arXiv-2612.29342-b31b1b.svg"></a> &ensp;
  <a href="https://dagroup-pku.github.io/SwiftWAM/"><img src="https://img.shields.io/badge/Project-Page-9c1927.svg"></a> &ensp;
  <a href="https://huggingface.co/Laplx/SwiftWAM"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-ffc107.svg"></a> &ensp;
  <a href="https://huggingface.co/papers/2612.29342"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Paper-ffc107.svg"></a> &ensp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg"></a>
</p>

## 💡 Introduction

**SwiftWAM** is a compact world-action model (WAM) trained from scratch on frozen visual features. Instead of a multi-billion-parameter video or vision-language backbone, it plans in the latent space of a small frozen encoder (DINOv2-S / DINOv3-S, 16 × 16 × 384 per view) and conditions on frozen Flan-T5-Large instruction embeddings. **SwiftWAM-Async** uses the same weights and takes the world model off the frame-to-action path.

<p align="center">
  <img src="docs/assets/method_arch.png" width="100%"
       alt="(a) SwiftWAM architecture: DINOv2/v3-S features of the main and wrist views and Flan-T5-Large instruction embeddings feed the context encoder of a rolling world model with dense near slots t+1..t+8 and sparse far slots t+16..t+64; the near-term plan, recent main-view and current wrist features and proprioception feed a wrist Flow-IDM that outputs a 16-step action chunk, of which the first 2 steps are executed. (b) rolling noise schedule. (c) frame-to-action latency of the synchronous and asynchronous variants">
</p>

- **Rolling multi-horizon world model.** A DiT-style flow-matching model predicts dense near-term slots (t+1 … t+8) and sparse far-horizon slots (up to t+64) from the last 4 frames, the instruction and the current wrist view(s). Clean estimates are cached across decisions; at every decision each slot is re-noised to the level that matches its distance and advanced with **one** guided Euler step (1 NFE). The first decision of an episode samples the whole plan in 4 steps.
- **Language-blind wrist Flow-IDM.** A flow-matching inverse dynamics model decodes a chunk of actions from the near-term plan, the recent main-view features, the current wrist view(s) and proprioception. It never sees the instruction, so language enters only through the plan; IDMs of several training seeds can be averaged.
- **Feature canonicalization.** On data with clean / randomized pairs, a `t+0` slot learns to map the current observation to its clean rendering (built into the WM); a separate single-frame canonicalizer is also available.
- **SwiftWAM-Async.** The IDM decodes the previous decision's cached plan and the world-model update runs after the action is sent.

This repository contains the model, two-stage training, the inference policy (SwiftWAM and SwiftWAM-Async), and the pipelines that build the RoboTwin 2.0 and LIBERO training data, including 3D appearance re-rendering and offline 2D augmentation. Benchmark evaluation harnesses, the memory variant (SwiftWAM-Hist) and the real-robot runtime are not included.

## 🚀 Quick start

```bash
git clone https://github.com/DAGroup-PKU/SwiftWAM.git && cd SwiftWAM
conda create -n swiftwam python=3.10 -y && conda activate swiftwam
pip install -e .              # pip install -e ".[data]" for the data pipelines
```

Tested with Python 3.10, CUDA 13.0, PyTorch 2.14.1, NumPy 1.26.4 and Transformers 4.57.6. The simulators (RoboTwin 2.0, LIBERO) are only needed for the data pipelines and are installed separately ([`THIRD_PARTY.md`](THIRD_PARTY.md)).

Train on a feature root ([Data](#-data)), then run the policy in your own control loop:

```python
import torch
from swiftwam.policy import Policy, policy_args

pol = Policy(policy_args(wm="runs/libero/wm_stage2/ckpt.pt",
                         idm="runs/libero/idm_s0.pt", idm_ens="runs/libero/idm_s1.pt,runs/libero/idm_s2.pt",
                         n_env=1), torch.device("cuda"))
row = pol.text_row("put the bowl on the plate")        # instruction -> language-table row (Flan-T5, encoded once)

fresh = True
while not done:
    acts = pol.step([(agentview, wrist)], [row], fresh=[fresh], proprio=[q])   # (1, 16, 7) action chunk
    for a in acts[0, :pol.a.exec]:                     # execute the first 2 actions, then decide again
        (agentview, wrist), q, done = env_step(a)
        if done:
            break
    fresh = False
```

Add `idm_stale="obs"` to `policy_args` for **SwiftWAM-Async**. Trained checkpoints (RoboTwin 2.0 with 3D re-rendering; LIBERO with synthetic data) and their loading code are on [Hugging Face](https://huggingface.co/Laplx/SwiftWAM). The frozen encoders are downloaded from Hugging Face by id (`facebook/dinov2-small`, `google/flan-t5-large`; `facebook/dinov3-vits16-pretrain-lvd1689m` is gated) or read from a local copy with `SWIFTWAM_WEIGHTS=<dir>` (`<dir>/<id>/`).

## 📦 Data

SwiftWAM trains on **feature roots**: frozen per-frame patch features of every camera, metadata, Flan-T5 instruction tables and the actions at full control rate. The format and how to bring your own robot data are described in [`docs/DATA.md`](docs/DATA.md). Two pipelines build roots from simulation:

| Pipeline | Source | Roots | Cameras / actions |
|---|---|---|---|
| [`scripts/data_robotwin.sh`](scripts/data_robotwin.sh) | RoboTwin 2.0, 50 tasks × 50 clean demonstrations | `rt_clean` (2,500 demos), `rt_2d` (+ 2D augmentation, 10,000), `rt_3d` (+ 3D re-rendering, 10,000) | head + 2 wrists / 14-D joints |
| [`scripts/data_libero.sh`](scripts/data_libero.sh) | LIBERO, 4 suites × 10 tasks × 50 demonstrations | `std` (2,000 demos), `2d` (+ 2D augmentation, 10,000) | agentview + wrist / 7-D end effector |

- **3D re-rendering** replays each clean demonstration with the same seed and joint path under randomized table / wall textures, lights and render-only distractors placed outside the arms' swept volume.
- **2D augmentation** makes offline copies of each clean demonstration (static-region patches, mild geometry, Fourier amplitude mixing, shadows, photometric and optics changes) and encodes them on the fly.

## 🏋️ Training

Each recipe in [`configs/`](configs) is one stage and runs with `scripts/launch.sh` (torchrun when `NGPU > 1`):

| Recipe | `configs/robotwin` (bimanual) | `configs/libero` (single arm) |
|---|---|---|
| `wm_stage1.sh` | main camera + language, 13 slots, 80k steps | main camera + language, 11 slots, 160k steps |
| `wm_stage2.sh` | + both wrists as context, `t+0` canonicalization slot, 60k steps | + wrist as context, motion-weighted loss, 20k steps |
| `idm.sh <seed>` | wrist Flow-IDM, 768 × 6 (127M), 32k steps | wrist Flow-IDM, 512 × 4 (39.5M), 48k steps |
| `canon.sh` | — | optional single-frame canonicalizer (512 × 8), 120k steps |

```bash
export DATA=data/robotwin/rt_3d
NGPU=4 bash scripts/launch.sh configs/robotwin/wm_stage1.sh
NGPU=4 bash scripts/launch.sh configs/robotwin/wm_stage2.sh
for s in 0 1 2; do bash scripts/launch.sh configs/robotwin/idm.sh $s; done
```

Outputs go to `$RUN_ROOT/<robotwin|libero>/` (default `runs/`): `wm_stage1/ckpt.pt`, `wm_stage2/ckpt.pt`, `idm_s<seed>.pt`. The WM's global batch is 64 = `NGPU` × per-GPU batch × `ACC`. Recipes read `ENC` (feature library), `TEXT` (instruction table), `SEED`, `ACC` and `S1` (stage-1 checkpoint) from the environment; other flags go after `--` (`bash scripts/launch.sh configs/libero/idm.sh 0 -- --steps 20000`). WM training resumes from `<out>/resume.pt`. On the LIBERO 2D-augmented root, the stage-2 WM and the IDMs of the paper also drop the main or the wrist camera (10% each): append `-- --cam_drop 0.1,0.1` to `configs/libero/wm_stage2.sh` and `configs/libero/idm.sh`.

## 🤖 Inference

[`swiftwam.policy`](swiftwam/policy.py) holds the policy; `Policy.step` keeps the per-environment histories and batches any number of environments (`slots`, up to `n_env`).

| WM | `obs` item (uint8 RGB, 256 × 256) | `proprio` | Actions per decision |
|---|---|---|---|
| `configs/robotwin` | `(head, left_wrist, right_wrist)` | 14-D joint positions | 16 joint-position waypoints |
| `configs/libero` | `(agentview, wrist)` | end-effector position + gripper joints (5-D) | 16 end-effector deltas + gripper, in [-1, 1] |

| Option (`policy_args`) | Default | Meaning |
|---|---|---|
| `idm_stale` | `""` | `"obs"`: SwiftWAM-Async |
| `idm_ens` | `""` | IDMs of other training seeds, averaged with `idm` |
| `roll` | `1,0,8` | Euler steps per decision, re-noising offset, borrowing window for slots without a cached estimate |
| `sampler` | `scratch4` | synchronous sampler of the first decision of an episode |
| `cfg` | `3.0` | language classifier-free guidance of the WM |
| `fsteps` | `2` | Euler steps of the Flow-IDM |
| `exec` | `2` | actions executed per decision (one WM frame) |
| `ensemble` | `-1` | ≥ 0: temporal ensembling of the executed actions (0.01 for the RoboTwin recipe) |
| `canon` | `""` | canonicalizer checkpoint (`configs/libero/canon.sh`) |

Frames must look like the training data: the same 256 × 256 resize (RoboTwin: `render_robotwin.to256` after the JPEG round trip `render_robotwin.jpeg`) and the same orientation (LIBERO renders are flipped upright).

## 📊 Results

Success rates (%) reported in the paper; all models are trained from scratch.

**RoboTwin 2.0** (official C2R protocol, 50 tasks × 100 episodes each for Easy and Hard; DINOv2-S):

| Training data | SwiftWAM Easy / Hard / **Avg** | SwiftWAM-Async Easy / Hard / **Avg** |
|---|---|---|
| Clean | 83.92 / 11.96 / **47.94** | 84.48 / 12.56 / **48.52** |
| + 2D augmentation | 85.82 / 36.08 / **60.95** | 84.40 / 35.38 / **59.89** |
| + 3D re-rendering | 85.36 / 72.10 / **78.73** | 84.22 / 72.58 / **78.40** |

On the 3D re-rendered data, π<sub>0.5</sub> fine-tuned on the same data reaches 63.83 and the strongest parameter-matched from-scratch baseline (GAWM-X) 73.61.

**LIBERO family:**

| Model | Training data | Std | Plus | PRO-Obj | PRO-Pos | PRO-Task | PRO-Sem | Para |
|---|---|---|---|---|---|---|---|---|
| SwiftWAM | Std | 94.6 | 52.3 | 74.2 | 0.0 | 11.0 | 91.7 | 80.7 |
| SwiftWAM | + 2D augmentation | 96.5 | 67.4 | 74.3 | 0.3 | 8.9 | 92.1 | 82.8 |
| SwiftWAM | + synthetic data\* | 96.2 | 81.1 | 75.2 | 36.5 | 29.7 | 94.0 | 95.5 |
| SwiftWAM-Async | + synthetic data\* | 95.5 | 80.4 | 75.1 | 36.0 | 28.7 | 93.1 | 97.1 |

\* about 31k additional rendered domain-randomization, relayout and scene demonstrations plus instruction paraphrases; their generator is not part of this repository (the paraphrase table is: `swiftwam/datagen/lists/`).

## 🗂️ Repository layout

```
swiftwam/
  model.py           world model: context encoder (history + wrist + language), AdaLN target stream over future slots
  fm.py              flow matching, shifted schedule, rolling training loss, rolling 1-NFE inference
  train.py           world-model training (two stages) and the optional canonicalizer; DDP via torchrun
  idm.py             language-blind wrist Flow-IDM
  policy.py          inference: Policy (SwiftWAM / SwiftWAM-Async), step(), text_row(), the optional canonicalizer
  data.py            GPU-resident feature store, balanced sampling, multi-view / sharded feature libraries
  encode.py          frozen DINOv2-S / DINOv3-S features and Flan-T5 instruction tables
  render_robotwin.py, render_libero.py, datagen/   training-data construction
configs/             training recipes (robotwin: bimanual, libero: single arm)
scripts/             launch.sh (training), data_robotwin.sh, data_libero.sh
docs/                DATA.md (feature-root format, pipelines, own data); project page (GitHub Pages)
```

## 🤗 Acknowledgements

SwiftWAM builds on the following open-source projects:

- [DINOv2](https://github.com/facebookresearch/dinov2) and [DINOv3](https://github.com/facebookresearch/dinov3)
- [Flan-T5](https://huggingface.co/google/flan-t5-large)
- [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) and [SAPIEN](https://github.com/haosulab/SAPIEN)
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [robosuite](https://github.com/ARISE-Initiative/robosuite) and [MuJoCo](https://github.com/google-deepmind/mujoco)
- [YCB](https://www.ycbbenchmarks.com/), [Google Scanned Objects](https://arxiv.org/abs/2204.11918) and [DTD](https://www.robots.ox.ac.uk/~vgg/data/dtd/) (3D re-rendering assets)

## 📄 License

MIT ([`LICENSE`](LICENSE)). Third-party components and their licenses are listed in [`THIRD_PARTY.md`](THIRD_PARTY.md); models trained on DINOv3 features are also subject to the DINOv3 License.

## 📖 Citation

```bibtex
@misc{chen2026swiftwam,
  title         = {{SwiftWAM}: Rolling Multi-Horizon Latent World-Action Models
                   from Scratch for Real-Time Manipulation},
  author        = {Hao Chen and Guodong Lv and Kewei Zhang and Wenbo Huang
                   and Yintianrun Zhang and Daquan Zhou},
  year          = {2026},
  eprint        = {2612.29342},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.29342}
}
```
