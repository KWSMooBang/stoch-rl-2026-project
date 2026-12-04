#!/usr/bin/env bash
# T060 chain (= submit_t059.sh with the T060/T061 GPU-0 sharing rule): RoboTwin residual GRPO runs, one at a time,
# physical GPU 0 only. Submit only when ALL hold (human instruction 2026-12-04):
#   (a) the GPU the harness will give (lowest index with < 1000 MiB used) is 0
#   (b) no StochRL t06x run is queued/running
#   (c) `flock -n /outputs/StochRL/gpu0.lock` succeeds (no out-of-harness GPU-0 job of T060/T061 in progress)
# run_t059.sh exits 3 before CUDA on any other GPU -> resubmit as <run_id>-rN.
# A failed run (OOM, Ray crash, timeout) is resubmitted as <base>-rN and resumes from the newest checkpoint
# (every 3 updates, /workspace/data0/t060/ckpt/<base>). Give up after MAX_FAIL failures or 2 consecutive failures
# without a new checkpoint.
# Gate: a spec with a gate file waits until that file exists (C1: /outputs/StochRL/t060/GO_C1).
# Budget: cap from /outputs/StochRL/t060/BUDGET (re-read before every submit) covers the harness runs of T060;
# a submit is skipped when used (results.tsv t060-*) + remaining estimate > cap.
# spec: <run_id>:<algo>:<seed>:<hours est>:<gate file or ->:<extra hydra overrides, comma-separated, or ->
# usage: nohup setsid vla_residual/submit_t060.sh "t060-grpo-s1:grpo:1:3.0:-:-" ... >> /outputs/StochRL/t060/chain.log 2>&1 &
set -uo pipefail
WT=$(cd "$(dirname "$0")/.." && pwd)
cd "$WT"
OUT=/outputs/StochRL
CK=/workspace/data0/t060/ckpt
LOCK=$OUT/gpu0.lock
MAX_FAIL=${MAX_FAIL:-5}
TOTAL=27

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
ok_submit() { [ "$(lowest_free)" = 0 ] && [ "$(n_active)" -eq 0 ] && flock -n "$LOCK" true; }
used_gpuh() { awk -F'\t' '$1 ~ /^t060-/ {s+=$5} END {printf "%.2f", s+0}' "$OUT/results.tsv" 2>/dev/null; }
last_ckpt() {
  local d
  for d in $(ls -d "$CK/$1/rlinf_logs/$1/checkpoints"/global_step_* 2>/dev/null | sed -E 's/.*global_step_//' | sort -n -r); do
    [ -n "$(ls -A "$CK/$1/rlinf_logs/$1/checkpoints/global_step_$d/actor" 2>/dev/null)" ] && { echo "$d"; return; }
  done
  echo 0
}
wait_end() { while grep -qE '^(queued|running)$' "$OUT/runs/$1/STATUS" 2>/dev/null; do sleep 60; done; }

log "T060 chain start: $*"
for spec in "$@"; do
  IFS=: read -r BASE ALGO SEED HOURS GATE XO <<< "$spec"
  EXTRA=(); [ "${XO:--}" != "-" ] && IFS=, read -r -a EXTRA <<< "$XO"
  if [ "${GATE:--}" != "-" ] && [ ! -e "$GATE" ]; then
    log "$BASE waits for gate file $GATE"
    until [ -e "$GATE" ]; do sleep 120; done
    log "gate $GATE present"
  fi
  n=0; fails=0; stuck=0
  while true; do
    until ok_submit; do sleep 60; done
    sleep 20; ok_submit || continue
    BUDGET=$(tr -dc '0-9.' < "$OUT/t060/BUDGET")
    U=$(used_gpuh); C0=$(last_ckpt "$BASE")
    REM=$(awk -v h="$HOURS" -v c="$C0" -v t=$TOTAL 'BEGIN{printf "%.2f", h*(t-c)/t+0.1}')
    if awk -v u="$U" -v h="$REM" -v b="$BUDGET" 'BEGIN{exit !(u+h>b)}'; then
      log "SKIP $BASE: used $U + remaining est $REM > cap $BUDGET (ckpt step $C0)"; echo "$BASE" >> "$OUT/t060/SKIPPED"; break
    fi
    ID=$BASE; [ $n -gt 0 ] && ID=$BASE-r$n
    while [ -e "$OUT/runs/$ID" ]; do n=$((n+1)); ID=$BASE-r$n; done
    log "submit $ID (used $U GPU-h, remaining est $REM, resume from step $C0, extra: ${EXTRA[*]:-none})"
    RUN_HOURS=$(awk -v h="$REM" 'BEGIN{printf "%.2f", h*1.4+0.3}') \
      /harness/launch.sh "$ID" 1 env T059_CKPT_ROOT=$CK T059_RAY_ROOT=/workspace/data0/t060/r \
      vla_residual/run_t059.sh "$ALGO" "$SEED" "${EXTRA[@]}"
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
    if [ $fails -ge $MAX_FAIL ] || [ $stuck -ge 2 ]; then log "give up $BASE (fails $fails, no-progress $stuck)"; echo "$BASE" >> "$OUT/t060/GAVE_UP"; break; fi
    log "$ID failed -> resubmit (resume from step $C1)"; sleep 120
  done
done
log "chain done"
