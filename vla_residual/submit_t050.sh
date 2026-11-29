#!/usr/bin/env bash
# T050 submit chain: GPU 0 or 1 only (GPU 3 forbidden), up to 2 runs in parallel (one per GPU).
# The harness gives the lowest-index GPU with < 1000 MiB used, so we only submit when GPU 0 or GPU 1 is free
# (then the lowest free index is 0 or 1) and none of ours is queued. run_t050.sh refuses (exit 3) any other GPU;
# a refused run is resubmitted as <run_id>-rN.
# Budget (human-approved cap 18 GPU-h): skip a run if
#   used (results.tsv t050-* gpu_h + T050_PRE_GPUH) + running t050 runs x est + est > cap.
#   The cap is re-read from $OUT/t050/BUDGET (one number) if that file exists, so it can be raised without a restart.
#   Order is fixed, so the skipped runs are the last ones (ppo-s2 first).
# usage: nohup setsid vla_residual/submit_t050.sh "t050-grpo-s0:grpo:0:3.2" ... > /outputs/StochRL/t050/chain.log 2>&1 &
set -uo pipefail
WT=$(cd "$(dirname "$0")/.." && pwd)
cd "$WT"
OUT=/outputs/StochRL
PRE=${T050_PRE_GPUH:-0.6}
MAXPAR=${T050_MAXPAR:-2}

log() { echo "[$(date -Is)] $*"; }
budget() { local b; b=$(cat "$OUT/t050/BUDGET" 2>/dev/null | tr -d ' \n'); [[ $b =~ ^[0-9]+([.][0-9]+)?$ ]] && echo "$b" || echo "${T050_BUDGET:-18}"; }
free_01() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | \
    awk -F', ' '($1==0||$1==1) && $2<1000 {f=1} END {print f+0}'; }
count() {  # count <status regex>
  local n=0 s
  for s in "$OUT"/runs/t050-*/STATUS; do
    [ -f "$s" ] || continue
    grep -qE "^($1)$" "$s" && n=$((n+1))
  done
  echo $n
}
used_gpuh() { awk -F'\t' -v pre="$PRE" '$1 ~ /^t050-/ {s+=$5} END {printf "%.2f", s+pre}' "$OUT/results.tsv" 2>/dev/null; }

log "T050 chain start: $*"
for spec in "$@"; do
  IFS=: read -r BASE ALGO SEED HOURS <<< "$spec"
  n=0
  while true; do
    until [ "$(count 'queued|running')" -lt "$MAXPAR" ] && [ "$(count queued)" -eq 0 ] && [ "$(free_01)" -eq 1 ]; do sleep 60; done
    U=$(used_gpuh); A=$(count running); B=$(budget)
    if awk -v u="$U" -v a="$A" -v h="$HOURS" -v b="$B" 'BEGIN{exit !(u+a*h+h>b)}'; then
      log "SKIP $BASE: budget used $U + running $A x $HOURS + est $HOURS > cap $B"; echo "$BASE" >> "$OUT/t050/SKIPPED"; break
    fi
    ID=$BASE; [ $n -gt 0 ] && ID=$BASE-r$n
    log "submit $ID (used $U GPU-h, running $A, est $HOURS, cap $B)"
    RUN_HOURS=$(awk -v h="$HOURS" 'BEGIN{printf "%.2f", h*1.4+0.2}') /harness/launch.sh "$ID" 1 vla_residual/run_t050.sh "$ALGO" "$SEED"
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
