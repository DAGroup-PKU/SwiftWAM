# Stage 1: world model on the agentview camera + language, from random initialisation.
# 11 future slots: dense t+1..t+8 and sparse t+16, 24, 32; 160k steps.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
MODULE=swiftwam.train
OUT=$OUT/wm_stage1
ARGS=(--data "$DATA" --encoder $ENC "${WM_COMMON[@]}"
  --lr 3e-4 --warmup 1000 --steps 160000 --save 5000 --keep 20000,40000,80000 --resume_every 2500
  --bs $BS --accum $ACC --out "$OUT")
