#!/usr/bin/env bash
# T044 submit chain, GPU 0 ONLY (human instruction 2026-11-28: cap 4.5 GPU-h incl. validation + smoke, GPU 1/3
# forbidden). Pre-registered gate: submit t044-bank-s0 only; after it ends wait for /outputs/StochRL/t044/GO or STOP
# (written by L1). GO -> t044-bank-s1, t044-bank-s2 (one at a time). STOP -> exit.
# One run at a time: submit only when GPU 0 is free (< 1000 MiB) and no t044-* run is queued/running (the harness
# picks the lowest free index -> GPU 0). run_t044.sh refuses any other GPU (exit 3) -> resubmitted as <run_id>-rN.
# Budget guard: skip a run if used (results.tsv t044-* gpu_h + T044_PRE_GPUH) + estimate > T044_BUDGET.
# usage: T044_PRE_GPUH=<validation+smoke GPU-h> nohup setsid vla_residual/submit_t044.sh > chain.log 2>&1 &
set -uo pipefail
WT=$(cd "$(dirname "$0")/.." && pwd)
cd "$WT"
OUT=/outputs/StochRL
GATE=$OUT/t044
BUDGET=${T044_BUDGET:-4.5}
PRE=${T044_PRE_GPUH:?validation + smoke GPU-h spent outside the harness}
HOURS=${T044_RUN_GPUH:-1.30}

log() { echo "[$(date -Is)] $*"; }
free_0() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | \
    awk -F', ' '$1==0 && $2<1000 {f=1} END {print f+0}'; }
count() {  # count <status regex> over t044-* runs
  local n=0 s
  for s in "$OUT"/runs/t044-*/STATUS; do
    [ -f "$s" ] || continue
    grep -qE "^($1)$" "$s" && n=$((n+1))
  done
  echo $n
}
used_gpuh() { awk -F'\t' -v pre="$PRE" '$1 ~ /^t044-/ {s+=$5} END {printf "%.2f", s+pre}' "$OUT/results.tsv" 2>/dev/null; }

submit() {  # submit <base_run_id> <seed>; returns after the run started on GPU 0 (or was skipped)
  local BASE=$1 SEED=$2 n=0 ID U G
  while true; do
    until [ "$(count 'queued|running')" -eq 0 ] && [ "$(free_0)" -eq 1 ]; do sleep 60; done
    sleep 20  # let the harness append the previous run's results.tsv row
    U=$(used_gpuh)
    if awk -v u="$U" -v h="$HOURS" -v b="$BUDGET" 'BEGIN{exit !(u+h>b)}'; then
      log "SKIP $BASE: budget used $U + est $HOURS > $BUDGET"; return 1
    fi
    ID=$BASE; [ $n -gt 0 ] && ID=$BASE-r$n
    log "submit $ID (used $U GPU-h, est $HOURS)"
    RUN_HOURS=$(awk -v h="$HOURS" 'BEGIN{printf "%.2f", h*1.4+0.2}') /harness/launch.sh "$ID" 1 vla_residual/run_t044.sh "$SEED"
    while [ "$(cat "$OUT/runs/$ID/STATUS" 2>/dev/null)" = queued ]; do sleep 30; done
    sleep 90
    G=$(cat "$OUT/runs/$ID/gpus" 2>/dev/null)
    if grep -q "REFUSE" "$OUT/runs/$ID/stdout.log" 2>/dev/null; then
      log "$ID refused on GPU $G -> resubmit"; n=$((n+1)); [ $n -gt 20 ] && { log "give up $BASE"; return 1; }
      sleep 120; continue
    fi
    log "$ID running on GPU $G"
    LAST_ID=$ID
    return 0
  done
}

log "start T044 chain (budget $BUDGET, pre $PRE, est/run $HOURS)"
submit t044-bank-s0 0 || { log "s0 not submitted -> exit"; exit 1; }
until [ "$(count 'queued|running')" -eq 0 ]; do sleep 120; done
log "$LAST_ID ended: $(cat "$OUT/runs/$LAST_ID/STATUS" 2>/dev/null); waiting for $GATE/GO or $GATE/STOP (L1)"
until [ -f "$GATE/GO" ] || [ -f "$GATE/STOP" ]; do sleep 300; done
if [ -f "$GATE/STOP" ]; then log "STOP found -> chain ends"; exit 0; fi
log "GO found -> s1, s2"
submit t044-bank-s1 1 && until [ "$(count 'queued|running')" -eq 0 ]; do sleep 120; done
submit t044-bank-s2 2
log "chain done"
