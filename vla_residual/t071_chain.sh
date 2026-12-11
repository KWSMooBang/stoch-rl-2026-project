#!/usr/bin/env bash
# T071 chain: continue the 6 pi0 RoboTwin adjust_bottle(+DR) runs 27 -> 30 updates on GPU 2 only, one at a time,
# order GRPO s0 -> s1 -> s2 -> PPO s0 -> s1 -> s2 (t071_offrun.sh; human instruction 2026-12-11: GPU 0/1 = T070,
# GPU 4 = T072, GPU 3 never). A run starts when GPU 2 is usable (< 1000 MiB, gpu2.lock and the harness
# /queue/locks/<uuid>.lock free); a busy GPU is re-polled every 10 min (one "[NEEDS-HUMAN]" line after 2 h idle).
# Budget (cap /outputs/StochRL/t071/BUDGET, GPU-h): a run starts only if logged T071 GPU-h (smoke included) + its
# estimate <= cap; otherwise SKIPPED. Last line of chain.log: exactly "chain done".
# usage: nohup setsid vla_residual/t071_chain.sh >> /outputs/StochRL/t071/chain.log 2>&1 < /dev/null &
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
P=/outputs/StochRL
T=$P/t071
Q=$T/queue.txt
OLOG=$T/offharness.log
G=2
EST=${T071_EST:-0.6}
export RUN_HOURS=${RUN_HOURS:-2}
C63=/workspace/data0/t063/ckpt_runs; C69=/workspace/data0/t069/ckpt_runs
src() { echo "$1/$2/rlinf_logs/$2/checkpoints/global_step_27"; }
mkdir -p "$T"
log() { echo "[$(date -Is)] $*"; }
[ -s "$Q" ] || printf '%s\n' \
  "t071-pi0-grpo-s0-u30 grpo 0 $EST $(src $C63 t063-pi0-grpo-s0)" \
  "t071-pi0-grpo-s1-u30 grpo 1 $EST $(src $C69 t069-pi0-grpo-s1)" \
  "t071-pi0-grpo-s2-u30 grpo 2 $EST $(src $C69 t069-pi0-grpo-s2)" \
  "t071-pi0-ppo-s0-u30 ppo 0 $EST $(src $C69 t069-pi0-ppo-s0)" \
  "t071-pi0-ppo-s1-u30 ppo 1 $EST $(src $C69 t069-pi0-ppo-s1)" \
  "t071-pi0-ppo-s2-u30 ppo 2 $EST $(src $C69 t069-pi0-ppo-s2)" > "$Q"
cp "$Q" "$T/queue_initial.txt" 2>/dev/null || true

used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$G" | tr -dc '0-9'; }
usable() {
  local uuid
  [ "$(used)" -lt 1000 ] || return 1
  uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$G" | tr -d ' ')
  ( flock -n 7 || exit 1; flock -n 6 || exit 1 ) 7>"$P/gpu$G.lock" 6>"/queue/locks/$uuid.lock" || return 1
  return 0
}
logged() { awk '$3=="end" {for(i=1;i<=NF;i++) if ($i ~ /^gpu_h=/) {split($i,a,"="); s+=a[2]}} END {printf "%.3f", s+0}' "$OLOG" 2>/dev/null; }

log "chain start pid $$, gpu $G, RUN_HOURS $RUN_HOURS, cap $(cat "$T/BUDGET") GPU-h, queue: $(tr '\n' ';' < "$Q")"
waited0=$(date +%s); warned=0
while [ -s "$Q" ]; do
  if ! usable; then
    if [ $warned = 0 ] && [ $(( $(date +%s) - waited0 )) -gt 7200 ]; then
      log "[NEEDS-HUMAN] T071-pi0-u30: gpu$G not usable for > 2 h (used $(used) MiB or locked)"; warned=1
    fi
    sleep 600; continue
  fi
  line=$(head -1 "$Q")
  read -r id algo seed est srcd <<< "$line"
  cap=$(tr -dc '0-9.' < "$T/BUDGET"); c=$(logged)
  if awk -v c="$c" -v e="$est" -v b="$cap" 'BEGIN{exit !(c+e>b)}'; then
    sed -i 1d "$Q"; log "SKIP $id: logged $c + est $est > cap $cap GPU-h"; echo "$id" >> "$T/skipped.txt"; continue
  fi
  log "start $id ($algo seed $seed, est $est GPU-h, logged before $c, src $srcd)"
  ( cd "$HERE/.." && "$HERE/t071_offrun.sh" "$id" "$G" "$algo" "$seed" "$est" "$srcd" ) >> "$T/offrun_$id.log" 2>&1
  rc=$?
  if [ $rc -eq 75 ]; then log "$id could not take gpu$G (busy), retry in 10 min"; sleep 600; continue; fi
  sed -i 1d "$Q"
  log "$id finished rc=$rc status=$(cat "$P/runs/$id/STATUS" 2>/dev/null)"
  waited0=$(date +%s); warned=0
done
log "T071 chain done (skipped: $(tr '\n' ' ' < "$T/skipped.txt" 2>/dev/null))"
echo "chain done"
