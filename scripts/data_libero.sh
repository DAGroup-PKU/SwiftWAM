#!/bin/bash
# LIBERO feature roots (docs/DATA.md "LIBERO"):
#   $DATA_ROOT/libero/std   the 2,000 standard demos (render/ + meta/ + text/), features = the clean rows of libero/2d
#   $DATA_ROOT/libero/2d    the 2,000 demos + 4 offline 2D-augmented copies each (10,000 demos)
#   $DATA_ROOT/libero/h5    IDM action files (<suite>/<task>_demo.hdf5 = the official LIBERO hdf5)
# Demos 45-49 of every task are the validation split. The optional stage "synthtext" builds an instruction table with
# 109 paraphrases per task (train with TEXT=flan-t5-large_augllm64).
#
#   LIBERO_DATASETS=<official LIBERO datasets dir> DATA_ROOT=<dir> GPUS="0 1" bash scripts/data_libero.sh [stage ...]
# Stages (default: all but synthtext, in this order): render meta h5 text 2d stdview norm [synthtext]
# Environment: WORKERS (render processes, default 16), COMPRESS=1 (compressed render npz), PY (python with LIBERO installed;
# MuJoCo EGL rendering).
set -euo pipefail
: "${LIBERO_DATASETS:?set LIBERO_DATASETS}" "${DATA_ROOT:?set DATA_ROOT}"
REPO=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-python}
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
SUITES=(libero_goal libero_spatial libero_object libero_10)  # also the task order of the roots
S=$DATA_ROOT/libero/std; O=$DATA_ROOT/libero/2d; H=$DATA_ROOT/libero/h5
read -r -a G <<< "${GPUS:-0}"
STAGES=("$@"); [ ${#STAGES[@]} -gt 0 ] || STAGES=(render meta h5 text 2d stdview norm)

shards() {  # one process per GPU (--shard i --nshard n), wait for all
  local i=0 pids=()
  for g in "${G[@]}"; do CUDA_VISIBLE_DEVICES=$g "$@" --shard $i --nshard ${#G[@]} & pids+=($!); i=$((i + 1)); done
  for p in "${pids[@]}"; do wait $p; done
}

for st in "${STAGES[@]}"; do
  echo "== $st"
  case $st in
    render)  # 256x256 agentview + eye-in-hand from the recorded simulator states, stride 2 (10 Hz)
      $PY -m swiftwam.render_libero --libero-root "$LIBERO_DATASETS" --out "$S" --suites "${SUITES[@]}" \
        --workers "${WORKERS:-16}" ${COMPRESS:+--compress} ;;
    meta)
      $PY -m swiftwam.render_libero --build-meta --out "$S" --suites "${SUITES[@]}" ;;
    h5)      # the IDM reads all 20 Hz actions of demo k from <suite>/<task>_demo.hdf5 (data/demo_k/actions)
      mkdir -p "$H"; for s in "${SUITES[@]}"; do ln -sfn "$(cd "$LIBERO_DATASETS/$s" && pwd)" "$H/$s"; done ;;
    text)    # original instructions, Flan-T5-Large, 64 tokens -> text/flan-t5-large_orig64.pt
      CUDA_VISIBLE_DEVICES=${G[0]} $PY -m swiftwam.encode --data "$S" --text --text_model google/flan-t5-large --text_maxlen 64 --tag orig64 ;;
    2d)      # 2D-augmented root: parameters / bank / shards, augment + encode (clean rows too)
      [ -f "$O/meta/a2d_params.json" ] || $PY -m swiftwam.datagen.libero build2d --std "$S" --out "$O"
      shards $PY -m swiftwam.datagen.libero encode2d --std "$S" --out "$O" ;;
    stdview) # clean root libero/std = clean rows of libero/2d
      $PY -m swiftwam.datagen.libero stdview --std "$S" --out "$O" ;;
    norm)    # two-view (head, wrist) norm feats/<enc>_wrist/norm.pt, used by configs/libero/wm_stage2.sh
      $PY -m swiftwam.datagen.libero norm --root "$O"
      $PY -m swiftwam.datagen.libero norm --root "$S" ;;
    synthtext)  # paraphrase table of the 40 original tasks (109 paraphrases each + the original) -> text/flan-t5-large_augllm64.pt
      CUDA_VISIBLE_DEVICES=${G[0]} $PY -m swiftwam.encode --data "$S" --text --text_model google/flan-t5-large --text_maxlen 64 \
        --para_file "$REPO/swiftwam/datagen/lists/libero_para_aug_llm_all.json" --tag augllm64 ;;
    *) echo "unknown stage $st" >&2; exit 2 ;;
  esac
done
echo "data_libero: done (${STAGES[*]})"
