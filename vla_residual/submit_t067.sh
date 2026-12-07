#!/usr/bin/env bash
# T067 chain: GRPO group-size runs (run_t067.sh), strictly one at a time, in spec order, physical GPU 0 ONLY
# (human instruction 2026-12-07; GPUs 1-7 never, especially never 3).
# Submit a spec only when no other T067 run is queued/running and
#   - harness: the GPU the harness will give (lowest index with < 1000 MiB used) is 0 and
#     `flock -n /outputs/StochRL/gpu0.lock` succeeds; or
#   - off-harness fallback (spec: allowed when the harness cannot give GPU 0 for a long time): after OFF_AFTER (2)
#     consecutive refusals (harness handed another GPU, run_t067.sh exit 3) or a harness attempt still queued after
#     QUEUE_MAX_S (3600 s), GPU 0 with < 1000 MiB, gpu0.lock and the harness's /queue/locks/<uuid0>.lock free ->
#     vla_residual/t067_offrun.sh (same run dir / STATUS / results.tsv row, locks held for the whole run).
# A refused attempt is resubmitted as -rN after >= 2.5 min (refusals use no GPU-h).
# A failed run (OOM, Ray crash, timeout) is resubmitted as <base>-rN and resumes from the newest checkpoint
# (every 3 updates, /workspace/data0/t067/ckpt/<base>). Give up after MAX_FAIL (5) failures or 2 consecutive failures
# without a new checkpoint.
# Budget: cap from /outputs/StochRL/t067/BUDGET (re-read before every submit). A submit is skipped when
#   used (results.tsv t067-*, smokes included) + this run's remaining estimate > cap.
# spec: <run_id>:<seed>:<group size>:<hours est>
# usage: nohup setsid vla_residual/submit_t067.sh "t067-grpo-g4-s0:0:4:3.1" "t067-grpo-g16-s0:0:16:3.1" \
#          >> /outputs/StochRL/t067/chain.log 2>&1 &
set -uo pipefail
WT=$(cd "$(dirname "$0")/.." && pwd)
cd "$WT"
OUT=/outputs/StochRL
T=$OUT/t067
CK=/workspace/data0/t067/ckpt
MAX_FAIL=${MAX_FAIL:-5}
OFF_AFTER=${OFF_AFTER:-2}
QUEUE_MAX_S=${QUEUE_MAX_S:-3600}
RUN_HOURS_CAP=${RUN_HOURS_CAP:-4.5}
TOTAL=27
mkdir -p "$T/started"

log() { echo "[$(date -Is)] $*"; }
lowest_free() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<1000 {print $1; exit}'; }
gpu0_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | tr -dc '0-9'; }
UUID0=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 0 | tr -d ' ')
n_active() {
  local n=0 s
  for s in "$OUT"/runs/t067-*/STATUS; do
    [ -f "$s" ] || continue
    grep -qE '^(queued|running)$' "$s" && n=$((n+1))
  done
  echo $n
}
harness_ok() { [ "$(n_active)" -eq 0 ] && [ "$(lowest_free)" = 0 ] && flock -n "$OUT/gpu0.lock" true; }
off_ok() { [ "$(n_active)" -eq 0 ] && [ "$(gpu0_used)" -lt 1000 ] && flock -n "$OUT/gpu0.lock" true && flock -n "/queue/locks/$UUID0.lock" true; }
used_gpuh() { awk -F'\t' '$1 ~ /^t067-/ {s+=$5} END {printf "%.2f", s+0}' "$OUT/results.tsv" 2>/dev/null; }
last_ckpt() {
  local d
  for d in $(ls -d "$CK/$1/rlinf_logs/$1/checkpoints"/global_step_* 2>/dev/null | sed -E 's/.*global_step_//' | sort -n -r); do
    [ -f "$CK/$1/rlinf_logs/$1/checkpoints/global_step_$d/actor/model_state_dict/full_weights.pt" ] && { echo "$d"; return; }
  done
  echo 0
}
wait_end() { while grep -qE '^(queued|running)$' "$OUT/runs/$1/STATUS" 2>/dev/null; do sleep 60; done; }

run_spec() {
  local BASE=$1 SEED=$2 GS=$3 HOURS=$4
  local n=0 fails=0 stuck=0 refused=0 ID U C0 C1 REM BUDGET ST MODE RH t0
  local CMD=(env T059_CKPT_ROOT=$CK T059_RAY_ROOT=/workspace/data0/t067/r vla_residual/run_t067.sh grpo "$SEED" "$GS")
  while true; do
    MODE=""
    until [ -n "$MODE" ]; do
      if [ $refused -lt "$OFF_AFTER" ] && harness_ok; then sleep 20; harness_ok && MODE=h
      elif [ $refused -ge "$OFF_AFTER" ] && off_ok; then MODE=o
      else sleep 60; fi
    done
    BUDGET=$(tr -dc '0-9.' < "$T/BUDGET")
    U=$(used_gpuh); C0=$(last_ckpt "$BASE")
    REM=$(awk -v h="$HOURS" -v c="$C0" -v t=$TOTAL 'BEGIN{printf "%.2f", h*(t-c)/t+0.1}')
    if awk -v u="$U" -v h="$REM" -v b="$BUDGET" 'BEGIN{exit !(u+h>b)}'; then
      log "SKIP $BASE: used $U + remaining est $REM > cap $BUDGET (ckpt step $C0)"
      echo "$BASE" >> "$T/SKIPPED"; return
    fi
    ID=$BASE; [ $n -gt 0 ] && ID=$BASE-r$n
    while [ -e "$OUT/runs/$ID" ]; do n=$((n+1)); ID=$BASE-r$n; done
    RH=$(awk -v h="$REM" -v c="$RUN_HOURS_CAP" 'BEGIN{x=h*1.4+0.3; printf "%.2f", (x>c?c:x)}')
    log "submit $ID ($([ "$MODE" = o ] && echo off-harness || echo harness) GPU 0; used $U, remaining est $REM, RUN_HOURS $RH, resume from step $C0)"
    if [ "$MODE" = o ]; then
      RUN_HOURS=$RH setsid nohup vla_residual/t067_offrun.sh "$ID" 0 "${CMD[@]}" > "$T/offrun_$ID.log" 2>&1 &
      local OP=$!
      while [ ! -e "$OUT/runs/$ID/STATUS" ] && kill -0 $OP 2>/dev/null; do sleep 5; done
      if [ ! -e "$OUT/runs/$ID/STATUS" ]; then
        log "$ID off-harness start failed: $(tail -1 "$T/offrun_$ID.log")"; sleep 60; continue
      fi
    else
      RUN_HOURS=$RH /harness/launch.sh "$ID" 1 "${CMD[@]}"
    fi
    n=$((n+1)); t0=$(date +%s)
    while [ "$(cat "$OUT/runs/$ID/STATUS" 2>/dev/null)" = queued ]; do
      sleep 30
      if [ $(( $(date +%s) - t0 )) -gt "$QUEUE_MAX_S" ] && [ $refused -lt "$OFF_AFTER" ]; then
        log "$ID still queued after ${QUEUE_MAX_S}s -> later attempts may go off-harness"; refused=$OFF_AFTER
      fi
    done
    sleep 90
    if grep -q "REFUSE" "$OUT/runs/$ID/stdout.log" 2>/dev/null; then
      refused=$((refused+1))
      log "$ID refused on GPU $(cat "$OUT/runs/$ID/gpus" 2>/dev/null) ($refused) -> resubmit after 2.5 min"
      [ $n -gt 30 ] && { log "give up $BASE (refusals)"; echo "$BASE" >> "$T/GAVE_UP"; return; }
      sleep 150; continue
    fi
    log "$ID running on GPU $(cat "$OUT/runs/$ID/gpus" 2>/dev/null)"
    touch "$T/started/$BASE"
    wait_end "$ID"
    ST=$(cat "$OUT/runs/$ID/STATUS" 2>/dev/null); C1=$(last_ckpt "$BASE")
    log "$ID ended: $ST (ckpt step $C0 -> $C1)"
    [ "$ST" = done ] && return
    fails=$((fails+1))
    if [ "$C1" -gt "$C0" ]; then stuck=0; else stuck=$((stuck+1)); fi
    grep -qiE "out of memory|OutOfMemoryError" "$OUT/runs/$ID/stdout.log" 2>/dev/null && log "$ID: OOM"
    if [ $fails -ge $MAX_FAIL ] || [ $stuck -ge 2 ]; then
      log "give up $BASE (fails $fails, no-progress $stuck)"; echo "$BASE" >> "$T/GAVE_UP"; return
    fi
    log "$ID failed -> resubmit (resume from step $C1)"; sleep 120
  done
}

log "T067 chain start: $*"
for spec in "$@"; do
  IFS=: read -r BASE SEED GS HOURS <<< "$spec"
  run_spec "$BASE" "$SEED" "$GS" "$HOURS"
done
log "chain done"
