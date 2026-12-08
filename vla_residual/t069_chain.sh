#!/usr/bin/env bash
# T069 chain: 5 pi0 RoboTwin adjust_bottle runs, PPO first (s0, s1, s2), then GRPO (s1, s2), one run per GPU.
# One worker per GPU in {0, 1} from the start; the GPU-2 worker joins only after the T068 chain is done
# (last line of /outputs/StochRL/t068/chain.log == "chain done"). GPU 3 is never used, 4/5 not in this task.
# Each worker takes the next queued run when its GPU is usable (< 1000 MiB used, gpu<G>.lock and the harness
# /queue/locks/<uuid>.lock both free) and starts t069_offrun.sh (holds both locks for the whole run, resumes from
# checkpoints, harness-like bookkeeping). A busy GPU is re-polled every 10 min; when no T069 run is active and a worker
# has waited > 2 h, chain.log gets one "[NEEDS-HUMAN]" line.
# Budget (cap /outputs/StochRL/t069/BUDGET, GPU-h): a run starts only if
#   logged T069 GPU-h (all finished attempts, smokes included) + remaining estimate of active runs + its estimate <= cap;
# otherwise it is SKIPPED (queue order -> the GRPO runs are the first to go).
# usage: nohup setsid vla_residual/t069_chain.sh >> /outputs/StochRL/t069/chain.log 2>&1 < /dev/null &
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
P=/outputs/StochRL
T=$P/t069
Q=$T/queue.txt
OLOG=$T/offharness.log
T068LOG=$P/t068/chain.log
export RUN_HOURS=${RUN_HOURS:-4.5}
mkdir -p "$T"
log() { echo "[$(date -Is)] $*"; }
[ -s "$Q" ] || printf '%s\n' "t069-pi0-ppo-s0 ppo 0 3.45" "t069-pi0-ppo-s1 ppo 1 3.45" "t069-pi0-ppo-s2 ppo 2 3.45" \
  "t069-pi0-grpo-s1 grpo 1 3.2" "t069-pi0-grpo-s2 grpo 2 3.2" > "$Q"
cp "$Q" "$T/queue_initial.txt" 2>/dev/null || true

used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" | tr -dc '0-9'; }
usable() {   # GPU free of memory and of both locks (probed, then released)
  local g=$1 uuid
  [ "$(used "$g")" -lt 1000 ] || return 1
  uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$g" | tr -d ' ')
  ( flock -n 7 || exit 1; flock -n 6 || exit 1 ) 7>"$P/gpu$g.lock" 6>"/queue/locks/$uuid.lock" || return 1
  return 0
}
ckpt_of() {
  local id=$1 d
  for d in $(ls -d /workspace/data0/t069/ckpt_runs/$id/rlinf_logs/$id/checkpoints/global_step_* 2>/dev/null | sed -E 's/.*global_step_//' | sort -n -r); do
    echo "$d"; return; done; echo 0
}
committed() {   # finished-attempt GPU-h + remaining estimate of active runs
  local h a id est
  h=$(awk '$3=="end" {for(i=1;i<=NF;i++) if ($i ~ /^gpu_h=/) {split($i,a,"="); s+=a[2]}} END {printf "%.3f", s+0}' "$OLOG" 2>/dev/null)
  a=0
  for f in "$T"/active/*; do
    [ -f "$f" ] || continue
    id=$(basename "$f"); est=$(cat "$f")
    a=$(awk -v a="$a" -v e="$est" -v c="$(ckpt_of "$id")" 'BEGIN{printf "%.3f", a + e*(27-c)/27}')
  done
  awk -v h="${h:-0}" -v a="$a" 'BEGIN{printf "%.3f", h+a}'
}
n_active() { ls "$T"/active 2>/dev/null | wc -l; }
pop() {   # under the queue lock: next run that fits the budget (others SKIPPED); prints "id algo seed est" or nothing
  local line id algo seed est c cap
  while true; do
    line=$(head -1 "$Q"); [ -n "$line" ] || return 0
    sed -i 1d "$Q"
    read -r id algo seed est <<< "$line"
    cap=$(tr -dc '0-9.' < "$T/BUDGET"); c=$(committed)
    if awk -v c="$c" -v e="$est" -v b="$cap" 'BEGIN{exit !(c+e>b)}'; then
      log "SKIP $id: committed $c + est $est > cap $cap GPU-h" >&2; echo "$id" >> "$T/skipped.txt"; continue
    fi
    mkdir -p "$T/active"; echo "$est" > "$T/active/$id"
    echo "$line"; return 0
  done
}
push_front() { sed -i "1i $1" "$Q"; [ -s "$Q" ] || echo "$1" > "$Q"; }

worker() {
  local g=$1 waited0 warned=0 item id algo seed est rc
  if [ "$g" = 2 ]; then
    log "worker gpu2: waiting for the T068 chain ($T068LOG last line 'chain done')"
    until [ "$(tail -n 1 "$T068LOG" 2>/dev/null)" = "chain done" ]; do
      [ -s "$Q" ] || { log "worker gpu2: queue empty, exit"; return 0; }
      sleep 600; done
    log "worker gpu2: T068 chain done, joining"
  fi
  waited0=$(date +%s)
  while true; do
    [ -s "$Q" ] || { log "worker gpu$g: queue empty, exit"; return 0; }
    if ! usable "$g"; then
      if [ $warned = 0 ] && [ $(( $(date +%s) - waited0 )) -gt 7200 ] && [ "$(n_active)" -eq 0 ]; then
        log "[NEEDS-HUMAN] T069-pi0-seeds: no T069 GPU usable for > 2 h (gpu$g used $(used "$g") MiB or locked)"; warned=1
      fi
      sleep 600; continue
    fi
    item=$( { flock 5; pop; } 5>"$T/queue.lock" )
    [ -n "$item" ] || continue
    read -r id algo seed est <<< "$item"
    log "worker gpu$g: start $id ($algo seed $seed, est $est GPU-h, committed before $(committed))"
    ( cd "$HERE/.." && "$HERE/t069_offrun.sh" "$id" "$g" "$algo" "$seed" "$est" ) >> "$T/offrun_$id.log" 2>&1
    rc=$?
    rm -f "$T/active/$id"
    if [ $rc -eq 75 ]; then
      log "worker gpu$g: $id could not take gpu$g (busy), requeued"
      ( flock 5; push_front "$item" ) 5>"$T/queue.lock"
      sleep 600; continue
    fi
    log "worker gpu$g: $id finished rc=$rc status=$(cat "$P/runs/$id/STATUS" 2>/dev/null)"
    waited0=$(date +%s); warned=0
  done
}

log "chain start pid $$, RUN_HOURS $RUN_HOURS, cap $(cat "$T/BUDGET") GPU-h, queue: $(tr '\n' ';' < "$Q")"
worker 0 & W0=$!
sleep 90   # stagger the two starts (Ray heads, model loading)
worker 1 & W1=$!
worker 2 & W2=$!
wait $W0 $W1 $W2
log "T069 chain done (skipped: $(tr '\n' ' ' < "$T/skipped.txt" 2>/dev/null))"
echo "chain done"
