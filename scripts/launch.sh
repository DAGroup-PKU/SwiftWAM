#!/usr/bin/env bash
# Run one training recipe from configs/.
#   DATA=<feature root> NGPU=4 bash scripts/launch.sh configs/robotwin/wm_stage1.sh [recipe args] [-- extra CLI flags]
# A recipe is sourced with its positional arguments and sets MODULE (swiftwam.train or swiftwam.idm), OUT and ARGS
# (bash array of CLI flags). Flags after "--" are appended (later flags override earlier ones).
set -euo pipefail
cfg=$1; shift
pos=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do pos+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
: "${RUN_ROOT:=runs}"
NGPU=${NGPU:-1}
source "$cfg" ${pos[@]+"${pos[@]}"}
mkdir -p "$(dirname "$OUT")"
echo "[launch] $MODULE on $NGPU GPU(s) -> $OUT"
if [ "$MODULE" = swiftwam.train ] && [ "$NGPU" -gt 1 ]; then
  exec torchrun --standalone --nproc_per_node="$NGPU" -m "$MODULE" "${ARGS[@]}" "$@"
fi
exec python -m "$MODULE" "${ARGS[@]}" "$@"
