# SwiftWAM recipe for single-arm LIBERO-style data: agentview + one wrist camera, 7-D end-effector actions.
# DATA = a feature root built by scripts/data_libero.sh (or any root in the same format, docs/DATA.md).
: "${DATA:?set DATA to a feature root}"
OUT=${OUT:-$RUN_ROOT/libero}
ENC=${ENC:-dinov2_vits14}            # agentview feature library; the multi-view library <ENC>xw adds the wrist camera
TEXT=${TEXT:-flan-t5-large_orig64}   # instruction table under <DATA>/text/ (e.g. flan-t5-large_augllm64 with paraphrases)
WM_COMMON=(--text $TEXT --mode abs --K 4 --delta 1
  --d 1024 --depth 12 --heads 16 --ctx_depth 2 --head_w 1024
  --n_fut 11 --tgt_offs 1,2,3,4,5,6,7,8,16,24,32 --far_clamp 8 --roll 0.5 --roll_sort --hw 0.5
  --alpha 13 --p_uni 0.3 --p_drop 0.1 --txt_noise 0.3 --wd 0.01 --ema 0.999 --compile --seed ${SEED:-0} --prefetch
  --bal 0.5)                         # balanced sampling: suites equal, tasks uniform, clean frames 50% within a task
ACC=${ACC:-2}
(( 64 % (NGPU * ACC) == 0 )) || { echo "NGPU*ACC must divide 64" >&2; exit 2; }
BS=$((64 / NGPU / ACC))              # global WM batch 64
export SWIFTWAM_FEATS_MMAP=1
