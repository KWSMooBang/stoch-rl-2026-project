#!/usr/bin/env bash
# T063: one out-of-harness GPU job under the L1 amendment (2026-12-05): GPU 0, 4 or 5 with >= 20 GB free, wrapped
# in that GPU's lock (/outputs/StochRL/gpu<N>.lock). Prefers 4, 5, then 0 (harness runs get 0 first).
# Polls every 60 s; logs start / end / GPU-h to /outputs/StochRL/t063/offharness.log.
# usage: vla_residual/t063_offharness.sh <tag> <command...>   (command sees CUDA_VISIBLE_DEVICES=<N>)
set -uo pipefail
TAG=${1:?tag}; shift
OUT=/outputs/StochRL
LOG=$OUT/t063/offharness.log
mkdir -p "$OUT/t063"
free_of() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -dc '0-9'; }
while true; do
  for g in ${T063_GPUS:-4 5 0}; do
    [ "$(free_of "$g")" -ge 20480 ] || continue
    exec 9>"$OUT/gpu$g.lock"
    if flock -n 9; then
      if [ "$(free_of "$g")" -ge 20480 ]; then
        T0=$(date +%s)
        echo "$(date -Is) $TAG start gpu=$g (free $(free_of "$g") MiB)" >> "$LOG"
        CUDA_VISIBLE_DEVICES=$g "$@"
        RC=$?
        T1=$(date +%s)
        echo "$(date -Is) $TAG end gpu=$g rc=$RC wall_s=$((T1-T0)) gpu_h=$(awk -v s=$((T1-T0)) 'BEGIN{printf "%.3f", s/3600}')" >> "$LOG"
        exit $RC
      fi
      flock -u 9
    fi
    exec 9>&-
  done
  sleep 60
done
