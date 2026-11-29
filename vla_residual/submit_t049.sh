#!/usr/bin/env bash
# T049 submit chain: GPU 0 or 1 only (task spec; GPU 3 never). Cap 4.5 GPU-h incl. validation.
# The harness gives the lowest-index free GPU (< 1000 MiB) and cannot be pinned, so submit only when that lowest free
# index is 0 or 1 and no t049-* run is queued/running. run_t049.sh refuses any other GPU (exit 3) -> resubmitted
# as <run_id>-rN.
# Budget guard: skip a run if used (results.tsv t049-* gpu_h + T049_PRE_GPUH) + estimate > T049_BUDGET.
# usage: T049_PRE_GPUH=<validation+smoke GPU-h> vla_residual/submit_t049.sh "t049-maxv-s0:vmax:0:1.3" ...
set -uo pipefail
WT=$(cd "$(dirname "$0")/.." && pwd)
cd "$WT"
OUT=/outputs/StochRL
BUDGET=${T049_BUDGET:-4.5}
PRE=${T049_PRE_GPUH:?validation + smoke GPU-h spent outside the harness}

log() { echo "[$(date -Is)] $*"; }
lowest_free() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | \
    awk -F', ' '$2<1000 {print $1; exit}'; }
ok_gpu() { local g; g=$(lowest_free); [ "$g" = 0 ] || [ "$g" = 1 ]; }
count() {  # count <status regex> over t049-* runs
  local n=0 s
  for s in "$OUT"/runs/t049-maxv-*/STATUS; do
    [ -f "$s" ] || continue
    grep -qE "^($1)$" "$s" && n=$((n+1))
  done
  echo $n
}
used_gpuh() { awk -F'\t' -v pre="$PRE" '$1 ~ /^t049-/ {s+=$5} END {printf "%.2f", s+pre}' "$OUT/results.tsv" 2>/dev/null; }

log "start T049 chain (budget $BUDGET, pre $PRE)"
for spec in "$@"; do
  IFS=: read -r BASE COND SEED HOURS <<< "$spec"
  n=0
  while true; do
    until [ "$(count 'queued|running')" -eq 0 ] && ok_gpu; do sleep 60; done
    sleep 20  # let the harness append the previous run's results.tsv row
    U=$(used_gpuh)
    if awk -v u="$U" -v h="$HOURS" -v b="$BUDGET" 'BEGIN{exit !(u+h>b)}'; then
      log "SKIP $BASE: budget used $U + est $HOURS > $BUDGET"; break
    fi
    ID=$BASE; [ $n -gt 0 ] && ID=$BASE-r$n
    log "submit $ID (used $U GPU-h, est $HOURS, lowest free GPU $(lowest_free))"
    RUN_HOURS=$(awk -v h="$HOURS" 'BEGIN{printf "%.2f", h*1.4+0.2}') /harness/launch.sh "$ID" 1 vla_residual/run_t049.sh "$COND" "$SEED"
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
