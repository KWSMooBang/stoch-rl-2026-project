#!/usr/bin/env bash
# T061 chain: RoboTwin OFT-base residual GRPO runs, one at a time, physical GPU 0 only (shared with T060).
# Submit only when (a) the GPU the harness will give (lowest index with < 1000 MiB used) is 0, (b) no StochRL t06x
# run is queued/running, (c) `flock -n /outputs/StochRL/gpu0.lock` succeeds (no off-harness GPU-0 job holds it).
# run_t061.sh exits 3 before CUDA on any other GPU -> resubmit as <run_id>-rN.
# A failed run (OOM, Ray crash, timeout) is resubmitted as <base>-rN; run_t061.sh resumes it from the newest
# checkpoint (every 3 updates, /workspace/data0/t061/ckpt/<base>). Give up on a base after MAX_FAIL failures
# or after 2 consecutive failures without a new checkpoint.
# Budget: cap from /outputs/StochRL/t061/BUDGET (re-read before every submit); a submit is skipped when
# used (results.tsv t061-*) + remaining estimate > cap. Remaining estimate = HOURS x (27 - ckpt step) / 27 + 0.1.
# usage: nohup setsid vla_residual/submit_t061.sh "t061-place_container_plate-grpo-s0:place_container_plate:grpo:0:4.0" \
#          "t061-handover_block-grpo-s0:handover_block:grpo:0:5.5:-2.5" >> /outputs/StochRL/t061/chain.log 2>&1 &
# spec = <run id>:<task>:<algo>:<seed>:<GPU-h estimate>[:<initial log sigma>] (default log sigma: config, -1.5)
set -uo pipefail
WT=$(cd "$(dirname "$0")/.." && pwd)
cd "$WT"
OUT=/outputs/StochRL
CK=/workspace/data0/t061/ckpt
MAX_FAIL=${MAX_FAIL:-5}
TOTAL=27
RUN_SCRIPT=${RUN_SCRIPT:-vla_residual/run_t061b.sh}   # 2026-12-05: run_t061b = OOM fix (restart every 3 updates, clear_cache 1)

log() { echo "[$(date -Is)] $*"; }
lowest_free() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<1000 {print $1; exit}'; }
n_active() {
  local n=0 s
  for s in "$OUT"/runs/t06*/STATUS; do
    [ -f "$s" ] || continue
    grep -qE '^(queued|running)$' "$s" && n=$((n+1))
  done
  echo $n
}
lock_free() { ( flock -n 9 ) 9>"$OUT/gpu0.lock"; }
ok_submit() { [ "$(lowest_free)" = 0 ] && [ "$(n_active)" -eq 0 ] && lock_free; }
used_gpuh() { awk -F'\t' '$1 ~ /^t061-/ {s+=$5} END {printf "%.2f", s+0}' "$OUT/results.tsv" 2>/dev/null; }
last_ckpt() {
  local d
  for d in $(ls -d "$CK/$1/rlinf_logs/$1/checkpoints"/global_step_* 2>/dev/null | sed -E 's/.*global_step_//' | sort -n -r); do
    [ -n "$(ls -A "$CK/$1/rlinf_logs/$1/checkpoints/global_step_$d/actor" 2>/dev/null)" ] && { echo "$d"; return; }
  done
  echo 0
}
wait_end() { while grep -qE '^(queued|running)$' "$OUT/runs/$1/STATUS" 2>/dev/null; do sleep 60; done; }

log "T061 chain start: $*"
for spec in "$@"; do
  IFS=: read -r BASE TASK ALGO SEED HOURS LOGSTD <<< "$spec"
  EXTRA=(); [ -n "${LOGSTD:-}" ] && EXTRA=("actor.model.vr_init.init_logstd=$LOGSTD")
  n=0; fails=0; stuck=0
  [ "$(last_ckpt "$BASE")" -ge $TOTAL ] && { log "$BASE already at step $TOTAL: skip"; continue; }
  while true; do
    until ok_submit; do sleep 60; done
    sleep 20; ok_submit || continue
    BUDGET=$(tr -dc '0-9.' < "$OUT/t061/BUDGET")
    U=$(used_gpuh); C0=$(last_ckpt "$BASE")
    REM=$(awk -v h="$HOURS" -v c="$C0" -v t=$TOTAL 'BEGIN{printf "%.2f", h*(t-c)/t+0.1}')
    if awk -v u="$U" -v h="$REM" -v b="$BUDGET" 'BEGIN{exit !(u+h>b)}'; then
      log "SKIP $BASE: used $U + remaining est $REM > cap $BUDGET (ckpt step $C0)"; echo "$BASE" >> "$OUT/t061/SKIPPED"; break
    fi
    ID=$BASE; [ $n -gt 0 ] && ID=$BASE-r$n
    while [ -e "$OUT/runs/$ID" ]; do n=$((n+1)); ID=$BASE-r$n; done
    log "submit $ID (used $U GPU-h, remaining est $REM, resume from step $C0)"
    RUN_HOURS=$(awk -v h="$REM" 'BEGIN{printf "%.2f", h*1.4+0.3}') /harness/launch.sh "$ID" 1 $RUN_SCRIPT "$TASK" "$ALGO" "$SEED" "${EXTRA[@]}"
    n=$((n+1))
    while [ "$(cat "$OUT/runs/$ID/STATUS" 2>/dev/null)" = queued ]; do sleep 30; done
    sleep 90
    G=$(cat "$OUT/runs/$ID/gpus" 2>/dev/null)
    if grep -q "REFUSE" "$OUT/runs/$ID/stdout.log" 2>/dev/null; then
      log "$ID refused on GPU $G -> resubmit"; [ $n -gt 30 ] && { log "give up $BASE"; break; }
      sleep 120; continue
    fi
    log "$ID running on GPU $G"
    wait_end "$ID"
    ST=$(cat "$OUT/runs/$ID/STATUS" 2>/dev/null); C1=$(last_ckpt "$BASE")
    log "$ID ended: $ST (ckpt step $C0 -> $C1)"
    [ "$ST" = done ] && break
    fails=$((fails+1))
    if [ "$C1" -gt "$C0" ]; then stuck=0; else stuck=$((stuck+1)); fi
    if grep -qiE "out of memory|OutOfMemoryError" "$OUT/runs/$ID/stdout.log" 2>/dev/null; then log "$ID: OOM"; fi
    if [ $fails -ge $MAX_FAIL ] || [ $stuck -ge 2 ]; then log "give up $BASE (fails $fails, no-progress $stuck)"; echo "$BASE" >> "$OUT/t061/GAVE_UP"; log "chain stop (no next task after a give-up)"; exit 1; fi
    log "$ID failed -> resubmit (resume from step $C1)"; sleep 120
  done
done
log "chain done"
