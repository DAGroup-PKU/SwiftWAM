# Optional feature canonicalizer (d512 x 8, ~55M): maps the features of a perturbed frame to those of the same state rendered
# cleanly; trained on the (augmented, clean) pairs of DATA (e.g. the 2D-augmented root of scripts/data_libero.sh), 20% identity
# pairs. At test time pass it to the policy with --canon.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
MODULE=swiftwam.train
S1=${S1:-$OUT/wm_stage1/ckpt.pt}     # its feature normalization is used
OUT=$OUT/canon
export SWIFTWAM_FEATS_CPU=1 SWIFTWAM_PAIRS_LAZY=1
ARGS=(--canon "$DATA" --encoder $ENC --canon_norm "$S1" --canon_pid 0.2
  --K 1 --n_fut 1 --mode abs --alpha 3 --d 512 --depth 8 --heads 8
  --bs 256 --steps 120000 --save 10000 --compile --prefetch --out "$OUT")
