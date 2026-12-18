# Stage 2: add the current wrist frame as context (not predicted; zero-initialised input layer) and a motion-weighted
# loss (alpha 3); warm start from stage 1; 20k steps, lr 3e-5. Two-view normalization: head statistics of stage 1 and
# wrist statistics from DATA (written by `scripts/data_libero.sh norm`).
# On the 2D-augmented root the paper also drops the main or the wrist camera (10% each): append -- --cam_drop 0.1,0.1
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
MODULE=swiftwam.train
S1=${S1:-$OUT/wm_stage1/ckpt.pt}
NORM2=${NORM2:-$DATA/feats/${ENC}_wrist/norm.pt}
[ -f "$NORM2" ] || { echo "missing two-view norm $NORM2 (run scripts/data_libero.sh norm, or set NORM2)" >&2; exit 2; }
OUT=$OUT/wm_stage2
ARGS=(--data "$DATA" --encoder ${ENC}xw --tgt_tok 256 --xin_zero --xtok_last "${WM_COMMON[@]}"
  --lw_motion 3 --lw_slot --init "$S1" --norm_from "$NORM2"
  --lr 3e-5 --warmup 200 --steps 20000 --save 2500 --keep 10000 --resume_every 2500
  --bs $BS --accum $ACC --out "$OUT")
