# Third-party components and licenses

SwiftWAM's own code (this repository) is released under the license in [`LICENSE`](LICENSE). It does **not** vendor any third-party source code. The simulators and frozen encoders below are installed / downloaded separately and remain under their own licenses. Revisions are the ones the code was tested with.

| Component | Used for | Upstream (tested revision) | License |
|---|---|---|---|
| RoboTwin 2.0 | bimanual simulation, demonstration collection, 3D re-rendering | `github.com/RoboTwin-Platform/RoboTwin` @ `ea8b21121ebb3cd201ff5b3fe361944ac94eda3f` (unmodified) | MIT (code); assets follow the RoboTwin asset terms |
| SAPIEN / CuRobo | RoboTwin simulator and planner | installed by the RoboTwin setup script (`sapien==3.0.0b1`, `curobo v0.7.8`) | see the respective projects |
| LIBERO | single-arm demonstrations and rendering | `github.com/Lifelong-Robot-Learning/LIBERO` @ `8f1084e3` | MIT |
| robosuite / MuJoCo | LIBERO simulator | `robosuite==1.4.0`, `mujoco==2.3.7` | MIT / Apache-2.0 |
| YCB, Google Scanned Objects, DTD | distractor meshes and textures of the RoboTwin 3D re-rendering (optional) | see `swiftwam/datagen/rt_dr3.py` | the datasets' own terms |
| DINOv2 ViT-S/14 | frozen visual encoder | Hugging Face `facebook/dinov2-small` | Apache-2.0 |
| DINOv3 ViT-S/16 | frozen visual encoder (optional) | Hugging Face `facebook/dinov3-vits16-pretrain-lvd1689m` (gated) | DINOv3 License (accept it on Hugging Face before downloading); models trained on DINOv3 features are derived from DINOv3 materials |
| Flan-T5-Large | frozen text encoder | Hugging Face `google/flan-t5-large` | Apache-2.0 |

RoboTwin hard-codes SAPIEN's `oidn` ray-tracing denoiser, which does not run on some recent GPUs. When `RT_DENOISER` is set, SwiftWAM's RoboTwin worker processes redirect that call to the given denoiser at run time (`scripts/data_robotwin.sh` sets `RT_DENOISER=optix`); the RoboTwin source is not modified.
