#!/usr/bin/env bash
# T062 (copy of t060_offharness.sh): run one out-of-harness GPU-0 job (validation, smoke, measurement) under the T060/T061 GPU-0 sharing rule
# (human instruction 2026-12-04):
#   - wrapped in `flock /outputs/StochRL/gpu0.lock`
#   - start only when GPU 0 has >= 20 GB free AND no StochRL t06x run is queued/running
# Waits (polling every 60 s) until both hold, takes the lock, re-checks, runs the command with CUDA_VISIBLE_DEVICES=0,
# and appends start / end / wall time to /outputs/StochRL/t062/offharness.log (GPU-h bookkeeping).
# usage: vla_residual/t062_offharness.sh <tag> <command...>
set -uo pipefail
TAG=${1:?tag}; shift
OUT=/outputs/StochRL
LOCK=$OUT/gpu0.lock
LOG=$OUT/t062/offharness.log
mkdir -p "$OUT/t062"
free0() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | tr -dc '0-9'; }
n_active() {
  local n=0 s
  for s in "$OUT"/runs/t06*/STATUS; do
    [ -f "$s" ] || continue
    grep -qE '^(queued|running)$' "$s" && n=$((n+1))
  done
  echo $n
}
ok() { [ "$(free0)" -ge 20480 ] && [ "$(n_active)" -eq 0 ]; }
until ok; do sleep 60; done
exec 9>"$LOCK"
flock 9
until ok; do sleep 60; done
T0=$(date +%s)
echo "$(date -Is) $TAG start (free $(free0) MiB)" >> "$LOG"
CUDA_VISIBLE_DEVICES=0 "$@"
RC=$?
T1=$(date +%s)
echo "$(date -Is) $TAG end rc=$RC wall_s=$((T1-T0)) gpu_h=$(awk -v s=$((T1-T0)) 'BEGIN{printf "%.3f", s/3600}')" >> "$LOG"
exit $RC
