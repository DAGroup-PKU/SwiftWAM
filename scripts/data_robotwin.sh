#!/bin/bash
# RoboTwin 2.0 feature roots (docs/DATA.md "RoboTwin 2.0"):
#   $DATA_ROOT/robotwin/rt_3d     2,500 clean demos + 3 appearance re-renderings of each (3D domain randomization)
#   $DATA_ROOT/robotwin/rt_clean  view of the 2,500 clean demos of rt_3d
#   $DATA_ROOT/robotwin/rt_2d     rt_3d with the re-renderings replaced by offline 2D augmentations of the clean demos
# Each root: meta/, h5/, text/flan-t5-large_seen64.pt, feats/<enc>{,_wl,_wr} (+ sharded view info) and feats/<enc>hwf.
#
#   ROBOTWIN_ROOT=<RoboTwin checkout> DATA_ROOT=<dir> DR_ASSETS=<YCB/GSO/DTD root> GPUS="0 1 2 3" \
#     bash scripts/data_robotwin.sh [stage ...]
# Stages (default: all, in this order): collect sweep dr3 dr3w root text encode views clean 2d
# Features: DINOv2-S (dinov2_vits14, 224x224 input). Environment: WORK (DR npz / swept volumes, default
# $DATA_ROOT/robotwin/work), WORKERS (simulator workers per stage, default 8), PY (python of the RoboTwin environment),
# RT_DENOISER (ray-tracing denoiser of the renders, default optix; RoboTwin's own oidn does not run on some recent GPUs).
# RoboTwin must be at ea8b211.
set -euo pipefail
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1} HDF5_USE_FILE_LOCKING=${HDF5_USE_FILE_LOCKING:-FALSE}  # worker processes
: "${ROBOTWIN_ROOT:?set ROBOTWIN_ROOT}" "${DATA_ROOT:?set DATA_ROOT}"
REPO=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-python}
export ROBOTWIN_ROOT RT_DENOISER=${RT_DENOISER:-optix} PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
ENC=dinov2_vits14; IMG=224
WORK=${WORK:-$DATA_ROOT/robotwin/work}; WORKERS=${WORKERS:-8}; read -r -a G <<< "${GPUS:-0}"
R3=$DATA_ROOT/robotwin/rt_3d; RC=$DATA_ROOT/robotwin/rt_clean; R2=$DATA_ROOT/robotwin/rt_2d
DRN=$WORK/dr3; SWP=$WORK/sweep
STAGES=("$@"); [ ${#STAGES[@]} -gt 0 ] || STAGES=(collect sweep dr3 dr3w root text encode views clean 2d)
GL=$(IFS=,; echo "${G[*]}")

shards() {  # shards <cmd...>: one process per GPU (--shard i --nshard n), wait for all
  local i=0 pids=()
  for g in "${G[@]}"; do CUDA_VISIBLE_DEVICES=$g "$@" --shard $i --nshard ${#G[@]} & pids+=($!); i=$((i + 1)); done
  for p in "${pids[@]}"; do wait $p; done
}

for st in "${STAGES[@]}"; do
  echo "== $st"
  case $st in
    collect)  # clean demonstrations: 50 tasks x the first 50 expert successes (seeds from 0) -> $ROBOTWIN_ROOT/data/demo_clean
      $PY -m swiftwam.render_robotwin collect --tasks all --workers "$WORKERS" --gpus "$GL" ;;
    sweep)  # asset catalog + swept volumes of every clean demo (no rendering)
      [ -f "${DR_ASSETS:?set DR_ASSETS}/catalog.json" ] || $PY -m swiftwam.datagen.rt_dr3 catalog --assets "$DR_ASSETS"
      $PY -m swiftwam.datagen.rt_dr3 sweep --assets "$DR_ASSETS" --sweep "$SWP" --tasks all --workers "$WORKERS" --gpus "$GL" ;;
    dr3)    # 3D DR head views, variants 1..3
      $PY -m swiftwam.datagen.rt_dr3 drfast --assets "${DR_ASSETS:?}" --sweep "$SWP" --tasks all --variants 1,2,3 --out "$DRN" \
        --workers "$WORKERS" --gpus "$GL" ;;
    dr3w)   # both wrist cameras of the same randomised scenes
      $PY -m swiftwam.datagen.rt_dr3 drfast --assets "${DR_ASSETS:?}" --sweep "$SWP" --tasks all --variants 1,2,3 --out "$DRN" \
        --keys wl,wr --workers "$WORKERS" --gpus "$GL" ;;
    root)   # meta / h5 / instruction lists of rt_3d (frames are decoded from the HDF5 / npz at encoding time)
      $PY -m swiftwam.render_robotwin root --out "$R3" --clean_root "$ROBOTWIN_ROOT/data/demo_clean" \
        --dr_root "$ROBOTWIN_ROOT/data|$DRN" --dr_variants 1,2,3 --tasks all --P 4 --workers 48 ;;
    text)   # per-demo table of the first 4 seen instructions, Flan-T5-Large, 64 tokens
      CUDA_VISIBLE_DEVICES=${G[0]} $PY -m swiftwam.encode --data "$R3" --text --text_model google/flan-t5-large --per_demo_aug 4 --tag seen64 --text_maxlen 64 ;;
    encode) # head / left wrist / right wrist, 16x16x384 per frame
      for k in rgb wl wr; do
        d=$ENC; [ $k = rgb ] || d=${ENC}_$k
        [ -f "$R3/feats/$d/info.json" ] || $PY -m swiftwam.encode --data "$R3" --encoder "$ENC" --img $IMG --alloc --key $k
        shards $PY -m swiftwam.encode --data "$R3" --encoder "$ENC" --key $k --src_h5 --compile --bs 512 --workers 24
      done ;;
    views)  # sharded view info + multi-view root feats/<enc>hwf
      $PY -m swiftwam.encode --data "$R3" --encoder "$ENC" --views wl,wr --view_name hwf --mmap_parts ;;
    clean)  # clean root = clean rows of rt_3d (no copy)
      $PY -m swiftwam.render_robotwin clean --src "$R3" --out "$RC" --encoder "$ENC" --views wl,wr --name hwf ;;
    2d)     # 2D-augmented root
      [ -f "$R2/meta/a2d_params.json" ] || $PY -m swiftwam.datagen.rt2d build --src "$R3" --out "$R2"
      $PY -m swiftwam.datagen.rt2d feats --src "$R3" --out "$R2" --encoder "$ENC"
      shards $PY -m swiftwam.datagen.rt2d encode --src "$R3" --out "$R2" --encoder "$ENC"
      $PY -m swiftwam.encode --data "$R2" --encoder "$ENC" --views wl,wr --view_name hwf --mmap_parts ;;
    *) echo "unknown stage $st" >&2; exit 2 ;;
  esac
done
echo "data_robotwin: done (${STAGES[*]})"
