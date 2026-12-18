# Stage 1: world model on the head camera + language, from random initialisation.
# 13 future slots: dense t+1..t+8 and sparse t+16, 24, 32, 48, 64; 80k steps.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
MODULE=swiftwam.train
OUT=$OUT/wm_stage1
ARGS=(--data "$DATA" --encoder $ENC "${WM_COMMON[@]}"
  --n_fut 13 --tgt_offs 1,2,3,4,5,6,7,8,16,24,32,48,64
  --steps 80000 --keep 40000 --save 5000 --resume_every 1000
  --bs $BS --accum $ACC --out "$OUT")
