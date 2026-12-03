#!/usr/bin/env bash
# T057 stage-1 GPU diagnostics (outside the harness): under flock /outputs/StochRL/gpu2.lock, CUDA_VISIBLE_DEVICES=2,
# only with >= 18 GB free on GPU 2. One RLinf launch per item; logs -> /outputs/StochRL/t057/diag/<name>{,.log}.
# usage: vla_residual/diag_t057.sh <name> <sac|dagger|crossq> [extra hydra overrides]   (env: VR_T057_PRE_EVAL ...)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
NAME=${1:?name}; ALGO=${2:?algo}; shift 2
D=/outputs/StochRL/t057/diag; mkdir -p "$D"
exec flock /outputs/StochRL/gpu2.lock bash -c '
  HERE=$1; D=$2; NAME=$3; ALGO=$4; shift 4
  free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 2; }
  until [ "$(free_mb)" -ge 18432 ]; do echo "[diag_t057] wait GPU2 free=$(free_mb)"; sleep 30; done
  echo "[diag_t057] $NAME start $(date -Is) free=$(free_mb) MiB"
  rm -rf "$D/$NAME"; T0=$(date +%s)
  CUDA_VISIBLE_DEVICES=2 RUN_ID=t057-diag-$NAME RUN_DIR=$D/$NAME "$HERE/run_t057.sh" "$ALGO" 0 "$@" > "$D/$NAME.log" 2>&1
  RC=$?
  echo "[diag_t057] $NAME rc=$RC wall=$(( $(date +%s) - T0 ))s" | tee -a "$D/wall.log"' _ "$HERE" "$D" "$NAME" "$ALGO" "$@"
