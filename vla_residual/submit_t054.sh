#!/usr/bin/env bash
# T054 submit chain, strictly sequential (one StochRL run at a time; T053-T056 share the GPU). Order fixed: mix, then
# mix_cost. GPU rule (L1 correction 2026-12-01): physical GPU 0 or 2 only (GPU 1 = lab_UNITAS-RL, >= 3 forbidden).
# The harness gives the lowest-index GPU with < 1000 MiB used and cannot be pinned. Submit only when ALL hold:
#   (a) GPU 2 memory.used < 1000 MiB
#   (b) no /outputs/StochRL/runs/t05[3-6]-*/STATUS is queued or running (a run's short memory dip between training
#       and evaluation must not look like a free GPU; T050 had 5 refusals from that)
#   (c) the lowest-index GPU with < 1000 MiB is 0 or 2 (only GPU 1 free -> wait)
# run_t054.sh refuses any other GPU (exit 3) before CUDA -> resubmitted as <run_id>-rN. External OOM -> one resubmit.
# Budget: cap 3.0 GPU-h incl. validation; skip a run if used (results.tsv t054-* gpu_h + T054_PRE_GPUH) + est > cap.
# usage: T054_PRE_GPUH=<x> nohup setsid vla_residual/submit_t054.sh "t054-mix-s0:mix:0:1.4" \
#          "t054-mixcost-s0:mix_cost:0:1.4" > /outputs/StochRL/t054/chain.log 2>&1 &
set -uo pipefail
WT=$(cd "$(dirname "$0")/.." && pwd)
cd "$WT"
OUT=/outputs/StochRL
BUDGET=${T054_BUDGET:-3.0}
PRE=${T054_PRE_GPUH:?validation GPU-h spent outside the harness}

log() { echo "[$(date -Is)] $*"; }
smi() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits; }
lowest_free() { smi | awk -F', ' '$2<1000 {print $1; exit}'; }
gpu2_free() { smi | awk -F', ' '$1==2 && $2<1000 {f=1} END {print f+0}'; }
n_active() {  # queued or running t053-t056 runs
  local n=0 s
  for s in "$OUT"/runs/t05[3-6]-*/STATUS; do
    [ -f "$s" ] || continue
    grep -qE "^(queued|running)$" "$s" && n=$((n+1))
  done
  echo $n
}
ok_submit() {
  local lf; lf=$(lowest_free)
  [ "$(gpu2_free)" -eq 1 ] && [ "$(n_active)" -eq 0 ] && { [ "$lf" = 0 ] || [ "$lf" = 2 ]; } \
    && flock -n /outputs/StochRL/gpu2.lock true   # (d) no T053-T056 validation / smoke holds the GPU-2 lock
}
used_gpuh() { awk -F'\t' -v pre="$PRE" '$1 ~ /^t054-/ {s+=$5} END {printf "%.2f", s+pre}' "$OUT/results.tsv" 2>/dev/null; }

log "T054 chain start (cap $BUDGET, pre $PRE): $*"
for spec in "$@"; do
  IFS=: read -r BASE MODE SEED HOURS <<< "$spec"
  n=0; oom=0
  while true; do
    until ok_submit; do sleep 60; done
    sleep 30; ok_submit || continue   # re-check after a pause (memory dips are short)
    U=$(used_gpuh)
    # est = actual GPU-h of the last finished t054 run when there is one (same config, same env steps), else HOURS
    LAST=$(awk -F'\t' '$1 ~ /^t054-/ && $2=="done" {h=$5} END {print h}' "$OUT/results.tsv" 2>/dev/null)
    [ -n "$LAST" ] && HOURS=$LAST
    if awk -v u="$U" -v h="$HOURS" -v b="$BUDGET" 'BEGIN{exit !(u+h>b)}'; then
      log "SKIP $BASE: used $U + est $HOURS > cap $BUDGET"; echo "$BASE" >> "$OUT/t054/SKIPPED"; break
    fi
    ID=$BASE; [ $n -gt 0 ] && ID=$BASE-r$n
    log "submit $ID (used $U GPU-h, est $HOURS, lowest free GPU $(lowest_free))"
    RUN_HOURS=$(awk -v h="$HOURS" 'BEGIN{printf "%.2f", h*1.4+0.2}') /harness/launch.sh "$ID" 1 vla_residual/run_t054.sh "$MODE" "$SEED"
    while [ "$(cat "$OUT/runs/$ID/STATUS" 2>/dev/null)" = queued ] || [ ! -f "$OUT/runs/$ID/STATUS" ]; do sleep 30; done
    sleep 90
    G=$(cat "$OUT/runs/$ID/gpus" 2>/dev/null)
    if grep -q "REFUSE" "$OUT/runs/$ID/stdout.log" 2>/dev/null; then
      log "$ID refused on GPU $G -> resubmit"; n=$((n+1)); [ $n -gt 20 ] && { log "give up $BASE"; break; }
      sleep 120; continue
    fi
    log "$ID running on GPU $G"
    # sequential: wait for this run to finish before the next spec (one StochRL run at a time)
    while grep -qE "^(queued|running)$" "$OUT/runs/$ID/STATUS" 2>/dev/null; do sleep 60; done
    ST=$(cat "$OUT/runs/$ID/STATUS" 2>/dev/null)
    log "$ID finished: $ST"
    if [ "$ST" != done ] && [ $oom -eq 0 ] && grep -qiE "out of memory|OutOfMemory|CUDA error: out of memory" "$OUT/runs/$ID/stdout.log" 2>/dev/null; then
      log "$ID OOM (external process?) -> one resubmit"; oom=1; n=$((n+1)); continue
    fi
    break
  done
done
log "chain done"
