#!/usr/bin/env bash
# T062: run one out-of-harness GPU job (smoke, measurement) under the spec amendment (human instruction 2026-12-05):
#   - GPU = one of 0 / 4 / 5 with >= 20 GB free (first such, or $GPUJOB_GPU if set), set directly as CUDA_VISIBLE_DEVICES
#   - wrapped in that GPU's lock (`flock /outputs/StochRL/gpu<G>.lock`); free memory re-checked after locking
# Appends start / end / GPU / wall time to /outputs/StochRL/t062/offharness.log (GPU-h bookkeeping).
# usage: vla_residual/t062_gpujob.sh <tag> <command...>
set -uo pipefail
TAG=${1:?tag}; shift
OUT=/outputs/StochRL
LOG=$OUT/t062/offharness.log
CANDS=${GPUJOB_GPU:-0 4 5}
mkdir -p "$OUT/t062"
free_of() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -dc '0-9'; }
while true; do
  for G in $CANDS; do
    [ "$(free_of "$G")" -ge 20480 ] || continue
    exec 9>"$OUT/gpu$G.lock"
    flock -n 9 || { exec 9>&-; continue; }
    if [ "$(free_of "$G")" -ge 20480 ]; then
      T0=$(date +%s)
      echo "$(date -Is) $TAG start gpu=$G (free $(free_of "$G") MiB)" >> "$LOG"
      CUDA_VISIBLE_DEVICES=$G "$@"
      RC=$?
      T1=$(date +%s)
      echo "$(date -Is) $TAG end gpu=$G rc=$RC wall_s=$((T1-T0)) gpu_h=$(awk -v s=$((T1-T0)) 'BEGIN{printf "%.3f", s/3600}')" >> "$LOG"
      exit $RC
    fi
    exec 9>&-
  done
  sleep 60
done
