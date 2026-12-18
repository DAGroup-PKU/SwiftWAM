# Language-blind wrist Flow-IDM (768 x 6, ~127M parameters). Train 3 seeds for the 3-IDM ensemble.
# Inputs: 3 history + current head frames, the 8-frame plan, current left / right wrist frames, 14-D joint positions.
# Output: 16 joint-space waypoints (2 per frame). Trained on ground-truth future frames.
#   DATA=... bash scripts/launch.sh configs/robotwin/idm.sh <seed>
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
SEED_IDM=${1:?seed}
MODULE=swiftwam.idm
S1=${S1:-$OUT/wm_stage1/ckpt.pt}     # supplies the data settings and the head-feature normalization
OUT=$OUT/idm_s$SEED_IDM.pt
ARGS=(--ih 3 --H 8 --d 768 --depth 6
  --wrist 1 --wkeys wl,wr --proprio qpos
  --steps 32000 --bs 256 --lr 5e-4 --wd 0.05 --noise 0.1 --fsteps 10 --trainval --prefetch
  --wm "$S1" --data "$DATA" --h5 "$DATA/h5" --seed $SEED_IDM --out "$OUT")
