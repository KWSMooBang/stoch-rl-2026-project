#!/usr/bin/env bash
# T058 stage-2 chain: RoboTwin residual runs, one at a time, physical GPU 0 only.
# Submit only when the GPU the harness will give (lowest index with < 1000 MiB used) is 0 and no t058 run is
# queued/running. run_t058.sh exits 3 before CUDA on any other GPU -> resubmit as <run_id>-rN.
# A run failing with CUDA OOM is resubmitted once. Budget: cap from /outputs/StochRL/t058/GO ("budget_gpuh=<x>")
# or T058_BUDGET, overridden by /outputs/StochRL/t058/BUDGET (re-read before every submit); a run is skipped when used (results.tsv t058-*) + estimate > cap.
# usage: nohup setsid vla_residual/submit_t058.sh "t058-adjust_bottle-grpo-s0:grpo:0:3.1" \
#          "t058-adjust_bottle-ppo-s0:ppo:0:3.1" >> /outputs/StochRL/t058/chain.log 2>&1 &
set -uo pipefail
WT=$(cd "$(dirname "$0")/.." && pwd)
cd "$WT"
OUT=/outputs/StochRL
GOF=$OUT/t058/GO
[ -f "$GOF" ] || { echo "no $GOF"; exit 1; }
BUDGET=${T058_BUDGET:-$(grep -oE 'budget_gpuh=[0-9.]+' "$GOF" | cut -d= -f2)}
BUDGET=${BUDGET:-6.5}

log() { echo "[$(date -Is)] $*"; }
lowest_free() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<1000 {print $1; exit}'; }
n_active() {
  local n=0 s
  for s in "$OUT"/runs/t058-*/STATUS; do
    [ -f "$s" ] || continue
    grep -qE '^(queued|running)$' "$s" && n=$((n+1))
  done
  echo $n
}
ok_submit() { [ "$(lowest_free)" = 0 ] && [ "$(n_active)" -eq 0 ]; }
used_gpuh() { awk -F'\t' '$1 ~ /^t058-/ {s+=$5} END {printf "%.2f", s+0}' "$OUT/results.tsv" 2>/dev/null; }
wait_end() { while grep -qE '^(queued|running)$' "$OUT/runs/$1/STATUS" 2>/dev/null; do sleep 60; done; }

log "T058 chain start (cap $BUDGET GPU-h): $*"
for spec in "$@"; do
  IFS=: read -r BASE ALGO SEED HOURS <<< "$spec"
  n=0; oom=0
  while true; do
    until ok_submit; do sleep 60; done
    sleep 20; ok_submit || continue
    [ -f "$OUT/t058/BUDGET" ] && BUDGET=$(tr -dc '0-9.' < "$OUT/t058/BUDGET")   # L1 may raise the cap here
    U=$(used_gpuh)
    if awk -v u="$U" -v h="$HOURS" -v b="$BUDGET" 'BEGIN{exit !(u+h>b)}'; then
      log "SKIP $BASE: used $U + est $HOURS > cap $BUDGET"; echo "$BASE" >> "$OUT/t058/SKIPPED"; break
    fi
    ID=$BASE; [ $n -gt 0 ] && ID=$BASE-r$n
    log "submit $ID (used $U GPU-h, est $HOURS)"
    RUN_HOURS=$(awk -v h="$HOURS" 'BEGIN{printf "%.2f", h*1.4+0.2}') /harness/launch.sh "$ID" 1 vla_residual/run_t058.sh "$ALGO" "$SEED"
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
