#!/usr/bin/env bash
# T055 chain: T052 PPO + distance PBRS (unchanged run_t052.sh ppo) at seeds 1, 2. One StochRL run at a time.
# Gate (recommended order): first submit only after T053 and T054 were submitted, i.e.
#   runs/t053-oracle-grpo-s0*/STATUS exists AND (runs/t054-mixcost-s0*/STATUS exists OR t054/SKIPPED), OR t055/GO.
# Submit only when all hold (re-checked after a 20 s pause):
#   (a)+(c) the GPU the harness will give (lowest index with < 1000 MiB used) is 0 or 2
#           (GPU 1 = lab_UNITAS-RL: if only GPU 1 is free, wait; GPU 3+ forbidden),
#   (b)     no runs/t05[3-6]-*/STATUS is queued or running (a train->eval memory dip is not a free GPU),
#   (d)     no T053-T056 validation / smoke holds /outputs/StochRL/gpu2.lock.
# run_t052.sh refuses any GPU outside {0,2} (exit 3, before CUDA) -> resubmit as <run_id>-rN.
# A run failing with CUDA OOM (external process) is resubmitted once.
# Budget: cap 2.8 GPU-h (results.tsv t055-* gpu_h); skip a run if used + est > cap.
# usage: nohup setsid vla_residual/submit_t055.sh "t055-dist-ppo-s1:1:1.3" "t055-dist-ppo-s2:2:1.3" \
#          >> /outputs/StochRL/t055/chain.log 2>&1 &
set -uo pipefail
WT=$(cd "$(dirname "$0")/.." && pwd)
cd "$WT"
OUT=/outputs/StochRL
BUDGET=${T055_BUDGET:-2.8}
mkdir -p "$OUT/t055"

log() { echo "[$(date -Is)] $*"; }
lowest_free() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<1000 {print $1; exit}'; }
n_active() {  # queued/running StochRL t053-t056 runs
  local n=0 s
  for s in "$OUT"/runs/t05[3-6]-*/STATUS; do
    [ -f "$s" ] || continue
    grep -qE '^(queued|running)$' "$s" && n=$((n+1))
  done
  echo $n
}
gate_open() {
  [ -f "$OUT/t055/GO" ] && return 0
  compgen -G "$OUT/runs/t053-oracle-grpo-s0*/STATUS" > /dev/null || return 1
  compgen -G "$OUT/runs/t054-mixcost-s0*/STATUS" > /dev/null || [ -f "$OUT/t054/SKIPPED" ]
}
ok_submit() {
  local lf; lf=$(lowest_free)
  { [ "$lf" = 0 ] || [ "$lf" = 2 ]; } && [ "$(n_active)" -eq 0 ] && flock -n /outputs/StochRL/gpu2.lock true
}
used_gpuh() { awk -F'\t' '$1 ~ /^t055-/ {s+=$5} END {printf "%.2f", s+0}' "$OUT/results.tsv" 2>/dev/null; }
wait_end() { while grep -qE '^(queued|running)$' "$OUT/runs/$1/STATUS" 2>/dev/null; do sleep 60; done; }

log "T055 chain start (cap $BUDGET): $*"
until gate_open; do sleep 120; done
log "gate open (T053/T054 submitted or GO)"
for spec in "$@"; do
  IFS=: read -r BASE SEED HOURS <<< "$spec"
  n=0; oom=0
  while true; do
    until ok_submit; do sleep 60; done
    sleep 20; ok_submit || continue   # memory dips are short
    U=$(used_gpuh)
    if awk -v u="$U" -v h="$HOURS" -v b="$BUDGET" 'BEGIN{exit !(u+h>b)}'; then
      log "SKIP $BASE: used $U + est $HOURS > cap $BUDGET"; echo "$BASE" >> "$OUT/t055/SKIPPED"; break
    fi
    ID=$BASE; [ $n -gt 0 ] && ID=$BASE-r$n
    log "submit $ID (used $U GPU-h, est $HOURS, lowest free GPU $(lowest_free))"
    RUN_HOURS=$(awk -v h="$HOURS" 'BEGIN{printf "%.2f", h*1.4+0.2}') /harness/launch.sh "$ID" 1 vla_residual/run_t052.sh ppo "$SEED"
    n=$((n+1))
    while [ "$(cat "$OUT/runs/$ID/STATUS" 2>/dev/null)" = queued ]; do sleep 30; done
    sleep 90
    G=$(cat "$OUT/runs/$ID/gpus" 2>/dev/null)
    if grep -q "REFUSE" "$OUT/runs/$ID/stdout.log" 2>/dev/null; then
      log "$ID refused on GPU $G -> resubmit"; [ $n -gt 20 ] && { log "give up $BASE"; break; }
      sleep 120; continue
    fi
    log "$ID running on GPU $G"
    wait_end "$ID"   # one StochRL run at a time; also lets us catch an external-OOM failure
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
