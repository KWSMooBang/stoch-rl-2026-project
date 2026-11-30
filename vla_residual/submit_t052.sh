#!/usr/bin/env bash
# T052 submit chain: GPU 0 or 1 only (GPU 3 forbidden). Order fixed: grpo first, then ppo.
# The harness gives the lowest-index GPU with < 1000 MiB used and cannot be pinned. Submit only when
#   (a) the lowest free GPU index is 0 or 1,
#   (b) #free GPUs among {0,1} > #running t052 runs  (a t052 run that briefly drops its memory between training and
#       evaluation must not count as a free GPU; T050 had 5 refusals from that), and no t052 run is queued.
# run_t052.sh refuses any other GPU (exit 3) before CUDA -> resubmitted as <run_id>-rN.
# Budget (cap 3.2 GPU-h incl. validation): skip a run if used (results.tsv t052-* gpu_h + T052_PRE_GPUH)
#   + running t052 runs x est + est > cap.
# usage: T052_PRE_GPUH=<x> nohup setsid vla_residual/submit_t052.sh "t052-dist-grpo-s0:grpo:0:1.3" \
#          "t052-dist-ppo-s0:ppo:0:1.3" > /outputs/StochRL/t052/chain.log 2>&1 &
set -uo pipefail
WT=$(cd "$(dirname "$0")/.." && pwd)
cd "$WT"
OUT=/outputs/StochRL
BUDGET=${T052_BUDGET:-3.2}
PRE=${T052_PRE_GPUH:?validation GPU-h spent outside the harness}

log() { echo "[$(date -Is)] $*"; }
lowest_free() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<1000 {print $1; exit}'; }
n_free_01() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | \
    awk -F', ' '($1==0||$1==1) && $2<1000 {n++} END {print n+0}'; }
count() {  # count <status regex> over t052-dist-* runs
  local n=0 s
  for s in "$OUT"/runs/t052-dist-*/STATUS; do
    [ -f "$s" ] || continue
    grep -qE "^($1)$" "$s" && n=$((n+1))
  done
  echo $n
}
ok_submit() {
  local lf; lf=$(lowest_free)
  { [ "$lf" = 0 ] || [ "$lf" = 1 ]; } && [ "$(count queued)" -eq 0 ] && [ "$(n_free_01)" -gt "$(count running)" ]
}
used_gpuh() { awk -F'\t' -v pre="$PRE" '$1 ~ /^t052-/ {s+=$5} END {printf "%.2f", s+pre}' "$OUT/results.tsv" 2>/dev/null; }

log "T052 chain start (cap $BUDGET, pre $PRE): $*"
for spec in "$@"; do
  IFS=: read -r BASE ALGO SEED HOURS <<< "$spec"
  n=0
  while true; do
    until ok_submit; do sleep 60; done
    sleep 20; ok_submit || continue   # re-check after a pause (memory dips are short)
    U=$(used_gpuh); A=$(count running)
    if awk -v u="$U" -v a="$A" -v h="$HOURS" -v b="$BUDGET" 'BEGIN{exit !(u+a*h+h>b)}'; then
      log "SKIP $BASE: used $U + running $A x $HOURS + est $HOURS > cap $BUDGET"; echo "$BASE" >> "$OUT/t052/SKIPPED"; break
    fi
    ID=$BASE; [ $n -gt 0 ] && ID=$BASE-r$n
    log "submit $ID (used $U GPU-h, running $A, est $HOURS, lowest free GPU $(lowest_free))"
    RUN_HOURS=$(awk -v h="$HOURS" 'BEGIN{printf "%.2f", h*1.4+0.2}') /harness/launch.sh "$ID" 1 vla_residual/run_t052.sh "$ALGO" "$SEED"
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
