#!/usr/bin/env bash
# T070 chain: 14 pi0.5 RoboTwin adjust_bottle runs to update 30 on GPU 0 and 1 (human instruction 2026-12-11; GPU 2 =
# T071, GPU 4 = T072, GPU 3 never). One queue (/outputs/StochRL/t070/queue.txt), two workers (GPU 0, GPU 1) take the
# next line in order: first A = 6 eval-only runs of the T065 step-30 checkpoints, then B = 8 runs continued 27 -> 30.
# A worker takes a run when its GPU is usable (< 1000 MiB used, gpu<G>.lock and harness /queue/locks/<uuid>.lock free)
# and starts t070_offrun.sh (holds both locks for the whole run, retries, harness-like bookkeeping). A busy GPU is
# re-polled every 5 min; when no T070 run is active and a worker has waited > 2 h, chain.log gets a "[NEEDS-HUMAN]" line.
# Budget (cap /outputs/StochRL/t070/BUDGET GPU-h, smokes included): a run starts only if
#   logged T070 GPU-h (finished attempts) + estimates of active runs + its estimate <= cap; otherwise SKIPPED.
# queue line: <run_id> <eval|train> <algo> <seed> <est GPU-h> <src ckpt dir> [hydra overrides...]
# usage: nohup setsid vla_residual/t070_chain.sh >> /outputs/StochRL/t070/chain.log 2>&1 < /dev/null &
# The last line of chain.log is exactly "chain done" when both workers have exited.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
P=/outputs/StochRL
T=$P/t070
Q=$T/queue.txt
OLOG=$T/offharness.log
export RUN_HOURS=${RUN_HOURS:-1.5}
mkdir -p "$T"
log() { echo "[$(date -Is)] $*"; }
[ -s "$Q" ] || { echo "[t070_chain] empty queue $Q" >&2; exit 2; }
cp "$Q" "$T/queue_initial.txt" 2>/dev/null || true

used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" | tr -dc '0-9'; }
usable() {   # GPU free of memory and of both locks (probed, then released)
  local g=$1 uuid
  [ "$(used "$g")" -lt 1000 ] || return 1
  uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$g" | tr -d ' ')
  ( flock -n 7 || exit 1; flock -n 6 || exit 1 ) 7>"$P/gpu$g.lock" 6>"/queue/locks/$uuid.lock" || return 1
  return 0
}
committed() {   # finished-attempt GPU-h + estimates of active runs
  local h a
  h=$(awk '$3=="end" {for(i=1;i<=NF;i++) if ($i ~ /^gpu_h=/) {split($i,a,"="); s+=a[2]}} END {printf "%.3f", s+0}' "$OLOG" 2>/dev/null)
  a=$(cat "$T"/active/* 2>/dev/null | awk '{s+=$1} END {printf "%.3f", s+0}')
  awk -v h="${h:-0}" -v a="$a" 'BEGIN{printf "%.3f", h+a}'
}
n_active() { ls "$T"/active 2>/dev/null | wc -l; }
pop() {   # under the queue lock: next run that fits the budget (others SKIPPED); prints the queue line or nothing
  local line id mode algo seed est rest c cap
  while true; do
    line=$(head -1 "$Q"); [ -n "$line" ] || return 0
    sed -i 1d "$Q"
    read -r id mode algo seed est rest <<< "$line"
    cap=$(tr -dc '0-9.' < "$T/BUDGET"); c=$(committed)
    if awk -v c="$c" -v e="$est" -v b="$cap" 'BEGIN{exit !(c+e>b)}'; then
      log "SKIP $id: committed $c + est $est > cap $cap GPU-h" >&2; echo "$id" >> "$T/skipped.txt"; continue
    fi
    mkdir -p "$T/active"; echo "$est" > "$T/active/$id"
    echo "$line"; return 0
  done
}
push_front() { if [ -s "$Q" ]; then sed -i "1i $1" "$Q"; else echo "$1" > "$Q"; fi; }

worker() {
  local g=$1 waited0 warned=0 item id mode algo seed est src rest rc
  waited0=$(date +%s)
  while true; do
    [ -s "$Q" ] || { log "worker gpu$g: queue empty, exit"; return 0; }
    if ! usable "$g"; then
      if [ $warned = 0 ] && [ $(( $(date +%s) - waited0 )) -gt 7200 ] && [ "$(n_active)" -eq 0 ]; then
        log "[NEEDS-HUMAN] T070-pi05-u30: no T070 GPU usable for > 2 h (gpu$g used $(used "$g") MiB or locked)"; warned=1
      fi
      sleep 300; continue
    fi
    item=$( { flock 5; pop; } 5>"$T/queue.lock" )
    [ -n "$item" ] || continue
    read -r id mode algo seed est src rest <<< "$item"
    log "worker gpu$g: start $id ($mode $algo seed $seed, est $est GPU-h, committed before $(committed))"
    # shellcheck disable=SC2086
    ( cd "$HERE/.." && "$HERE/t070_offrun.sh" "$id" "$g" "$mode" "$algo" "$seed" "$est" "$src" $rest ) >> "$T/offrun_$id.log" 2>&1
    rc=$?
    rm -f "$T/active/$id"
    if [ $rc -eq 75 ]; then
      log "worker gpu$g: $id could not take gpu$g (busy), requeued"
      ( flock 5; push_front "$item" ) 5>"$T/queue.lock"
      sleep 300; continue
    fi
    log "worker gpu$g: $id finished rc=$rc status=$(cat "$P/runs/$id/STATUS" 2>/dev/null)"
    waited0=$(date +%s); warned=0
  done
}

log "chain start pid $$, RUN_HOURS $RUN_HOURS, cap $(cat "$T/BUDGET") GPU-h, committed $(committed), queue: $(tr '\n' ';' < "$Q")"
worker 0 & W0=$!
sleep 90   # stagger the two starts (Ray heads, model loading)
worker 1 & W1=$!
wait $W0 $W1
log "T070 chain finished (skipped: $(tr '\n' ' ' < "$T/skipped.txt" 2>/dev/null))"
echo "chain done"
