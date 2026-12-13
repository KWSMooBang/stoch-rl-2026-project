#!/usr/bin/env bash
# T074: run one GPU job OUTSIDE the harness on physical GPU $T074_GPU (default 1; allowed 0 1 2 4 5, NEVER 3).
# Holds /outputs/StochRL/gpu<G>.lock and the harness's /queue/locks/<uuid>.lock (non-blocking) for the whole job,
# re-checks memory.used < 1000 MiB under the locks, refuses to start when the logged T074 GPU-h + 0.15 > 1.0,
# and logs start / end / GPU-h to /outputs/StochRL/t074/offharness.log.
# usage: T074_GPU=1 vla_residual/t074_gpu.sh <tag> <cmd...>
set -uo pipefail
G=${T074_GPU:-1}
case $G in 0|1|2|4|5) ;; *) echo "[t074] REFUSE gpu $G" >&2; exit 3 ;; esac
TAG=${1:?tag}; shift
P=/outputs/StochRL; T=$P/t074; LOG=$T/offharness.log; BUDGET=1.0
mkdir -p "$T"
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G | tr -dc '0-9'; }
all_h() { awk '$3=="end" {for(i=1;i<=NF;i++) if ($i ~ /^gpu_h=/) {split($i,a,"="); s+=a[2]}} END {printf "%.3f", s+0}' "$LOG" 2>/dev/null || echo 0; }
UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $G | tr -d ' ')
exec 7>"$P/gpu$G.lock"; flock -n 7 || { echo "[t074] gpu$G.lock busy" >&2; exit 75; }
exec 6>"/queue/locks/$UUID.lock"; flock -n 6 || { echo "[t074] harness lock of GPU $G busy" >&2; exit 75; }
[ "$(used)" -lt 1000 ] || { echo "[t074] GPU $G in use ($(used) MiB)" >&2; exit 75; }
if awk -v u="$(all_h)" -v b=$BUDGET 'BEGIN{exit !(u+0.15>b)}'; then echo "[t074] STOP: GPU-h $(all_h) + 0.15 > $BUDGET" >&2; exit 7; fi
T0=$(date +%s); echo "$(date -Is) $TAG start gpu=$G (used $(used) MiB)" >> "$LOG"
CUDA_VISIBLE_DEVICES=$G T074_GPU=$G "$@" 6>&- 7>&-
RC=$?
T1=$(date +%s)
echo "$(date -Is) $TAG end rc=$RC wall_s=$((T1-T0)) gpu_h=$(awk -v s=$((T1-T0)) 'BEGIN{printf "%.3f", s/3600}')" >> "$LOG"
exit $RC
