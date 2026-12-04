#!/usr/bin/env bash
# T061 stage 1: run several off-harness GPU-0 jobs back to back under ONE hold of /outputs/StochRL/gpu0.lock
# (start rule: GPU 0 free >= 20 GB and no StochRL t06x run queued/running; see t061_py.sh).
# usage: vla_residual/t061_gpu_batch.sh <tag> "<RT_TASK> <script.py> [args...]" ["<RT_TASK> <script.py> ..."]
# Each job's wall time is logged to /outputs/StochRL/t061/offharness.log (GPU-h = wall / 3600, 1 GPU).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
TAG=${1:?tag}; shift
LOG=/outputs/StochRL/t061/offharness.log
mkdir -p /outputs/StochRL/t061/logs
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0; }
n_active() { local n=0 s; for s in /outputs/StochRL/runs/t06*/STATUS; do [ -f "$s" ] && grep -qE '^(queued|running)$' "$s" && n=$((n+1)); done; echo $n; }
exec 9>/outputs/StochRL/gpu0.lock
while true; do
  flock 9
  [ "$(free_mb)" -ge 20480 ] && [ "$(n_active)" -eq 0 ] && break
  echo "[t061] lock held but GPU0 free $(free_mb) MiB / active t06x $(n_active): release, wait" >&2
  flock -u 9; sleep 10
done
echo "$(date -Is) $TAG lock acquired (free $(free_mb) MiB)" >> "$LOG"
i=0
for job in "$@"; do
  i=$((i+1)); read -r -a A <<< "$job"; TASK=${A[0]}; unset 'A[0]'
  t0=$(date +%s)
  echo "$(date -Is) $TAG.$i start task=$TASK ${A[*]}" >> "$LOG"
  if [[ ${A[1]} == *.sh ]]; then   # bash job (e.g. t061_smoke.sh): gets the task as its first argument
    J=("${A[@]}")
    T061_LOCKED=1 RT_TASK=$TASK CUDA_VISIBLE_DEVICES=0 "${J[0]}" "$TASK" "${J[@]:1}" > "/outputs/StochRL/t061/logs/${TAG}_$i.log" 2>&1
  else
    T061_LOCKED=1 RT_TASK=$TASK "$HERE/t061_py.sh" "${A[@]}" > "/outputs/StochRL/t061/logs/${TAG}_$i.log" 2>&1
  fi
  rc=$?; t1=$(date +%s)
  echo "$(date -Is) $TAG.$i end rc=$rc wall_s=$((t1-t0)) gpu_h=$(awk -v w=$((t1-t0)) 'BEGIN{printf "%.3f", w/3600}')" >> "$LOG"
done
echo "$(date -Is) $TAG lock released" >> "$LOG"
