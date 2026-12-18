# Stage 2: add the current frames of both wrist cameras as context (not predicted) and a t+0 slot that predicts the
# current frame rendered cleanly (feature canonicalization); warm start from stage 1; 14 slots; 60k steps.
# The t+0 slot needs clean / randomized pairs in DATA (rt_3d or rt_2d of scripts/data_robotwin.sh).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
MODULE=swiftwam.train
S1=${S1:-$OUT/wm_stage1/ckpt.pt}
OUT=$OUT/wm_stage2
ARGS=(--data "$DATA" --encoder ${ENC}hwf --tgt_tok 256 --xin_zero --xtok_last --prefetch "${WM_COMMON[@]}"
  --n_fut 14 --tgt_offs 0,1,2,3,4,5,6,7,8,16,24,32,48,64 --canon_slot --lw_motion 0
  --init "$S1" --init_offs --norm_from "$S1"
  --steps 60000 --keep 30000 --save 5000 --resume_every 1000
  --bs $BS --accum $ACC --out "$OUT")
