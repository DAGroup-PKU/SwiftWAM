# SwiftWAM recipe for bimanual RoboTwin-style data: head camera + two wrist cameras, 14-D joint actions.
# DATA = a feature root built by scripts/data_robotwin.sh (or any root in the same format, docs/DATA.md).
: "${DATA:?set DATA to a feature root}"
OUT=${OUT:-$RUN_ROOT/robotwin}
ENC=${ENC:-dinov2_vits14}            # head-camera feature library; the multi-view library <ENC>hwf adds both wrists
TEXT=${TEXT:-flan-t5-large_seen64}   # instruction table under <DATA>/text/
WM_COMMON=(--text $TEXT --mode abs --K 4 --delta 1
  --d 1280 --depth 12 --heads 20 --ctx_depth 2 --head_w 1024
  --alpha 13 --p_uni 0.3 --p_drop 0.1 --txt_noise 0.3
  --roll 0.5 --roll_sort --hw 0.5 --far_clamp 8
  --lr 3e-4 --wd 0.01 --warmup 1000 --ema 0.999 --trainval --compile --seed ${SEED:-0})
# global WM batch 64 = NGPU x per-GPU batch x ACC
ACC=${ACC:-2}
(( 64 % (NGPU * ACC) == 0 )) || { echo "NGPU*ACC must divide 64" >&2; exit 2; }
BS=$((64 / NGPU / ACC))
export SWIFTWAM_FEATS_MMAP=1         # sharded feature libraries are read on demand (a whole root does not fit in GPU memory)
