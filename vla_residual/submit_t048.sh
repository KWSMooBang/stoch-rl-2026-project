#!/usr/bin/env bash
# T048 submit chain, GPU T048_GPU only (default 0 = task spec; cap 4.5 GPU-h incl. validation; GPU 3 never).
# One run at a time: submit only when GPU T048_GPU is free (< 1000 MiB), every lower-index GPU is NOT free and no t048-*
# run is queued/running (the harness picks the lowest free index and cannot be pinned). run_t048.sh refuses any other GPU (exit 3) -> resubmitted as <run_id>-rN.
# Budget guard: skip a run if used (results.tsv t048-* gpu_h + T048_PRE_GPUH) + estimate > T048_BUDGET.
# usage: T048_PRE_GPUH=<validation+smoke GPU-h> nohup setsid vla_residual/submit_t048.sh \
#          "t048-vscore-s0:vscore:0:1.3" > chain.log 2>&1 &   (normally called by chain_t048.sh)
set -uo pipefail
WT=$(cd "$(dirname "$0")/.." && pwd)
cd "$WT"
OUT=/outputs/StochRL
BUDGET=${T048_BUDGET:-4.5}
G=${T048_GPU:-0}
lower_busy() { local i; for ((i=0;i<G;i++)); do [ "$(free_g $i)" -eq 0 ] || return 1; done; return 0; }
PRE=${T048_PRE_GPUH:?validation + smoke GPU-h spent outside the harness}

log() { echo "[$(date -Is)] $*"; }
free_g() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | \
    awk -F', ' -v g="$1" '$1==g && $2<1000 {f=1} END {print f+0}'; }
count() {  # count <status regex> over t048-* runs
  local n=0 s
  for s in "$OUT"/runs/t048-*/STATUS; do
    [ -f "$s" ] || continue
    grep -qE "^($1)$" "$s" && n=$((n+1))
  done
  echo $n
}
used_gpuh() { awk -F'\t' -v pre="$PRE" '$1 ~ /^t048-/ {s+=$5} END {printf "%.2f", s+pre}' "$OUT/results.tsv" 2>/dev/null; }

log "start T048 chain (budget $BUDGET, pre $PRE)"
for spec in "$@"; do
  IFS=: read -r BASE COND SEED HOURS <<< "$spec"
  n=0
  while true; do
    until [ "$(count 'queued|running')" -eq 0 ] && [ "$(free_g $G)" -eq 1 ] && lower_busy; do sleep 60; done
    sleep 20  # let the harness append the previous run's results.tsv row
    U=$(used_gpuh)
    if awk -v u="$U" -v h="$HOURS" -v b="$BUDGET" 'BEGIN{exit !(u+h>b)}'; then
      log "SKIP $BASE: budget used $U + est $HOURS > $BUDGET"; break
    fi
    ID=$BASE; [ $n -gt 0 ] && ID=$BASE-r$n
    log "submit $ID (used $U GPU-h, est $HOURS)"
    RUN_HOURS=$(awk -v h="$HOURS" 'BEGIN{printf "%.2f", h*1.4+0.2}') T048_GPU=$G /harness/launch.sh "$ID" 1 vla_residual/run_t048.sh "$COND" "$SEED"
    while [ "$(cat "$OUT/runs/$ID/STATUS" 2>/dev/null)" = queued ]; do sleep 30; done
    sleep 90
    G=$(cat "$OUT/runs/$ID/gpus" 2>/dev/null)
    if grep -q "REFUSE" "$OUT/runs/$ID/stdout.log" 2>/dev/null; then
      log "$ID refused on GPU $G -> resubmit"; n=$((n+1)); [ $n -gt 20 ] && { log "give up $BASE"; break; }
      sleep 120; continue
    fi
    log "$ID running on GPU $G"
    break
  done
done
log "chain done"
