#!/usr/bin/env bash
# T057 chain: stage-2 SAC re-runs, one StochRL t057 run at a time (priority order = argument order).
# Submit only when all hold (re-checked after a 20 s pause):
#   (a) the GPU the harness will give (lowest index with < 1000 MiB used) is allowed: 2; 1 with >= 18 GB free (L1 2026-12-03); 0 while
#       /outputs/StochRL/t058/GPU0_RESERVED is absent (GPU 3+ forbidden -> wait),
#   (b) no runs/t057-*/STATUS is queued or running,
#   (c) flock -n /outputs/StochRL/gpu2.lock succeeds (no non-harness GPU-2 job).
# run_t057.sh refuses any other GPU (exit 3, before CUDA) -> resubmit as <run_id>-rN. External OOM -> resubmit once.
# Budget: cap 3.6 GPU-h = stage-1 GPU time ($T057_STAGE1_GPUH) + results.tsv t057-* gpu_h; skip a run if
#   used + est > cap (runs are given in priority order, so the last one is skipped first).
# usage: nohup setsid vla_residual/submit_t057.sh "t057-sac-s0:sac:0:1.35" "t057-sac-temp-s0:sac_temp:0:1.35" \
#          >> /outputs/StochRL/t057/chain.log 2>&1 &
set -uo pipefail
WT=$(cd "$(dirname "$0")/.." && pwd)
cd "$WT"
OUT=/outputs/StochRL
BUDGET=${T057_BUDGET:-3.6}
STAGE1=${T057_STAGE1_GPUH:?stage-1 GPU-h}
mkdir -p "$OUT/t057"

log() { echo "[$(date -Is)] $*"; }
lowest_free() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<1000 {print $1; exit}'; }
gpu1_ok() { [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)" -ge 18432 ]; }
# L1 2026-12-03 (human-approved): {1,2}, plus 0 while GPU0_RESERVED is absent; GPU 1 only with >= 18 GB free
allowed() {
  case $1 in
    2) return 0 ;;
    1) gpu1_ok ;;
    0) [ ! -e "$OUT/t058/GPU0_RESERVED" ] ;;
    *) return 1 ;;
  esac
}
n_active() {
  local n=0 s
  for s in "$OUT"/runs/t057-*/STATUS; do
    [ -f "$s" ] || continue
    grep -qE '^(queued|running)$' "$s" && n=$((n+1))
  done
  echo $n
}
ok_submit() {
  local lf; lf=$(lowest_free)
  [ -n "$lf" ] && allowed "$lf" && [ "$(n_active)" -eq 0 ] && flock -n /outputs/StochRL/gpu2.lock true
}
used_gpuh() { awk -F'\t' -v s1="$STAGE1" '$1 ~ /^t057-/ {s+=$5} END {printf "%.2f", s+s1}' "$OUT/results.tsv" 2>/dev/null; }
wait_end() { while grep -qE '^(queued|running)$' "$OUT/runs/$1/STATUS" 2>/dev/null; do sleep 60; done; }

log "T057 chain start (cap $BUDGET, stage-1 $STAGE1 GPU-h): $*"
for spec in "$@"; do
  IFS=: read -r BASE VAR SEED HOURS <<< "$spec"
  n=0; oom=0
  while true; do
    until ok_submit; do sleep 60; done
    sleep 20; ok_submit || continue
    U=$(used_gpuh)
    if awk -v u="$U" -v h="$HOURS" -v b="$BUDGET" 'BEGIN{exit !(u+h>b)}'; then
      log "SKIP $BASE: used $U + est $HOURS > cap $BUDGET"; echo "$BASE" >> "$OUT/t057/SKIPPED"; break
    fi
    ID=$BASE; [ $n -gt 0 ] && ID=$BASE-r$n
    log "submit $ID (used $U GPU-h, est $HOURS, lowest free GPU $(lowest_free))"
    RUN_HOURS=$(awk -v h="$HOURS" 'BEGIN{printf "%.2f", h*1.4+0.2}') /harness/launch.sh "$ID" 1 vla_residual/run_t057.sh "$VAR" "$SEED"
    n=$((n+1))
    while [ "$(cat "$OUT/runs/$ID/STATUS" 2>/dev/null)" = queued ]; do sleep 30; done
    sleep 90
    G=$(cat "$OUT/runs/$ID/gpus" 2>/dev/null)
    if grep -q "REFUSE" "$OUT/runs/$ID/stdout.log" 2>/dev/null; then
      log "$ID refused on GPU $G -> resubmit"; [ $n -gt 20 ] && { log "give up $BASE"; break; }
      sleep 120; continue
    fi
    log "$ID running on GPU $G"
    wait_end "$ID"
    ST=$(cat "$OUT/runs/$ID/STATUS" 2>/dev/null)
    log "$ID ended: $ST"
    if [ "$ST" = failed ] && [ $oom -eq 0 ] && \
       grep -qiE "out of memory|OutOfMemoryError" "$OUT/runs/$ID/stdout.log" 2>/dev/null; then
      log "$ID failed with OOM -> resubmit once"; oom=1; sleep 120; continue
    fi
    break
  done
done
log "chain done"
