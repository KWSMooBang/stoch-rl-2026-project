#!/usr/bin/env bash
# T053 submit chain (one run: t053-oracle-grpo-s0). GPU rule (task spec + L1 correction 2026-12-01): physical GPU 0 or 2
# only (GPU 1 = lab_UNITAS-RL, GPU >= 3 forbidden). The harness gives the lowest-index GPU with < 1000 MiB used and
# cannot be pinned, so submit only when ALL hold (checked twice 20 s apart, the second time under the shared
# /outputs/StochRL/gpu2.lock so no lock-holding validation starts in between):
#   (a) GPU 2 uses < 1000 MiB,
#   (b) no /outputs/StochRL/runs/t05[3-6]-*/STATUS is queued or running (StochRL runs one at a time; a run that
#       briefly frees memory between training and evaluation must not look like a free GPU),
#   (c) the lowest GPU with < 1000 MiB is 0 or 2 (GPU 1 alone free -> wait).
# run_t053.sh refuses any other GPU before CUDA (exit 3) -> resubmitted as <run_id>-rN. An OOM failure (external
# process) is resubmitted once.
# usage: nohup setsid vla_residual/submit_t053.sh t053-oracle-grpo-s0:0:1.3 > /outputs/StochRL/t053/chain.log 2>&1 &
set -uo pipefail
WT=$(cd "$(dirname "$0")/.." && pwd)
cd "$WT"
OUT=/outputs/StochRL
LOCK=$OUT/gpu2.lock

log() { echo "[$(date -Is)] $*"; }
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1"; }
lowest_free() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<1000 {print $1; exit}'; }
n_active() {
  local n=0 s
  for s in "$OUT"/runs/t05[3-6]-*/STATUS; do
    [ -f "$s" ] || continue
    grep -qE "^(queued|running)$" "$s" && n=$((n+1))
  done
  echo $n
}
ok_submit() {
  local lf; lf=$(lowest_free)
  [ "$(used 2)" -lt 1000 ] && [ "$(n_active)" -eq 0 ] && { [ "$lf" = 0 ] || [ "$lf" = 2 ]; }
}

log "T053 chain start: $*"
for spec in "$@"; do
  IFS=: read -r BASE SEED HOURS <<< "$spec"
  n=0; oom=0
  while true; do
    until ok_submit; do sleep 60; done
    sleep 20
    ID=$BASE; [ $n -gt 0 ] && ID=$BASE-r$n
    # final check + submit under the lock (validations of other sessions take it before using GPU 2)
    exec {LFD}>"$LOCK"; flock "$LFD"
    if ! ok_submit; then flock -u "$LFD"; exec {LFD}>&-; continue; fi
    log "submit $ID (lowest free GPU $(lowest_free), GPU2 used $(used 2) MiB, active t053-6 runs $(n_active))"
    RUN_HOURS=$(awk -v h="$HOURS" 'BEGIN{printf "%.2f", h*1.4+0.2}') /harness/launch.sh "$ID" 1 vla_residual/run_t053.sh "$SEED"
    while [ "$(cat "$OUT/runs/$ID/STATUS" 2>/dev/null)" = queued ]; do sleep 30; done
    sleep 90
    flock -u "$LFD"; exec {LFD}>&-
    G=$(cat "$OUT/runs/$ID/gpus" 2>/dev/null)
    if grep -q "REFUSE" "$OUT/runs/$ID/stdout.log" 2>/dev/null; then
      log "$ID refused on GPU $G -> resubmit"; n=$((n+1)); [ $n -gt 20 ] && { log "give up $BASE"; break; }
      sleep 120; continue
    fi
    log "$ID running on GPU $G"
    # wait for the end; resubmit once on an OOM failure
    while grep -qE "^(queued|running)$" "$OUT/runs/$ID/STATUS" 2>/dev/null; do sleep 120; done
    ST=$(cat "$OUT/runs/$ID/STATUS" 2>/dev/null)
    log "$ID ended: $ST"
    if [ "$ST" != done ] && [ $oom -eq 0 ] && grep -qiE "out of memory|OutOfMemoryError" "$OUT/runs/$ID/stdout.log" 2>/dev/null; then
      log "$ID OOM -> resubmit once"; oom=1; n=$((n+1)); continue
    fi
    break
  done
done
log "chain done"
