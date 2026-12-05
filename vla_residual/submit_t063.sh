#!/usr/bin/env bash
# T063 chain (= submit_t060.sh for the pi0 base, run_t063.sh). One run at a time per spec, retried / resumed.
# Submit only when ALL hold:
#   (a) the GPU the harness will give (lowest index with < 1000 MiB used) is in T063_ALLOWED (default "0")
#   (b) StochRL t06x runs queued/running < T063_MAX_ACTIVE (default 1 = "0 others", the original GPU-0 rule;
#       L1 amendment 2026-12-05 with GPUs {0,4,5}: T063_ALLOWED="0 4 5" T063_MAX_ACTIVE=3)
#   (c) `flock -n /outputs/StochRL/gpu<that GPU>.lock` succeeds (no out-of-harness job on it)
# run_t063.sh exits 3 before CUDA on any other GPU -> resubmit as <run_id>-rN after >= 2 min.
# A failed run (OOM, Ray crash, timeout) is resubmitted as <base>-rN and resumes from the newest checkpoint
# (every 3 updates, /workspace/data0/t063/ckpt_runs/<base>). Give up after MAX_FAIL (5) failures or 2 consecutive
# failures without a new checkpoint.
# Budget: cap from /outputs/StochRL/t063/BUDGET (re-read before every submit) covers the harness runs of T063;
# a submit is skipped when used (results.tsv t063-*) + remaining estimate > cap.
# Submit lock: the whole "check -> launch -> run leaves the queue + 90 s" window is held under SUBMIT_LOCK (default
# T062's chain_submit.lock, shared with the T062 chain workers) so two chains never submit for the same free GPU.
# spec: <run_id>:<algo>:<seed>:<hours est>:<extra hydra overrides, comma-separated, or ->
# usage: nohup setsid vla_residual/submit_t063.sh "t063-pi0-grpo-s0:grpo:0:3.2:-" >> /outputs/StochRL/t063/chain.log 2>&1 &
set -uo pipefail
WT=$(cd "$(dirname "$0")/.." && pwd)
cd "$WT"
OUT=/outputs/StochRL
CK=/workspace/data0/t063/ckpt_runs
MAX_FAIL=${MAX_FAIL:-5}
ALLOWED=${T063_ALLOWED:-0}
MAX_ACTIVE=${T063_MAX_ACTIVE:-1}
TOTAL=27
SUBMIT_LOCK=${SUBMIT_LOCK:-$OUT/t062/chain_submit.lock}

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
ok_submit() {
  local g; g=$(lowest_free)
  [ -n "$g" ] && [[ " $ALLOWED " == *" $g "* ]] && [ "$(n_active)" -lt "$MAX_ACTIVE" ] && flock -n "$OUT/gpu$g.lock" true
}
used_gpuh() { awk -F'\t' '$1 ~ /^t063-/ {s+=$5} END {printf "%.2f", s+0}' "$OUT/results.tsv" 2>/dev/null; }
last_ckpt() {
  local d
  for d in $(ls -d "$CK/$1/rlinf_logs/$1/checkpoints"/global_step_* 2>/dev/null | sed -E 's/.*global_step_//' | sort -n -r); do
    [ -n "$(ls -A "$CK/$1/rlinf_logs/$1/checkpoints/global_step_$d/actor" 2>/dev/null)" ] && { echo "$d"; return; }
  done
  echo 0
}
wait_end() { while grep -qE '^(queued|running)$' "$OUT/runs/$1/STATUS" 2>/dev/null; do sleep 60; done; }

log "T063 chain start (allowed GPUs '$ALLOWED', max active t06x $MAX_ACTIVE): $*"
for spec in "$@"; do
  IFS=: read -r BASE ALGO SEED HOURS XO <<< "$spec"
  EXTRA=(); [ "${XO:--}" != "-" ] && IFS=, read -r -a EXTRA <<< "$XO"
  n=0; fails=0; stuck=0; refused=0
  while true; do
    exec 8>"$SUBMIT_LOCK"; flock 8
    until ok_submit; do sleep 60; done
    sleep 20; ok_submit || { flock -u 8; continue; }
    BUDGET=$(tr -dc '0-9.' < "$OUT/t063/BUDGET")
    U=$(used_gpuh); C0=$(last_ckpt "$BASE")
    REM=$(awk -v h="$HOURS" -v c="$C0" -v t=$TOTAL 'BEGIN{printf "%.2f", h*(t-c)/t+0.1}')
    if awk -v u="$U" -v h="$REM" -v b="$BUDGET" 'BEGIN{exit !(u+h>b)}'; then
      log "SKIP $BASE: used $U + remaining est $REM > cap $BUDGET (ckpt step $C0)"; echo "$BASE" >> "$OUT/t063/SKIPPED"; flock -u 8; break
    fi
    ID=$BASE; [ $n -gt 0 ] && ID=$BASE-r$n
    while [ -e "$OUT/runs/$ID" ]; do n=$((n+1)); ID=$BASE-r$n; done
    log "submit $ID (used $U GPU-h, remaining est $REM, resume from step $C0, extra: ${EXTRA[*]:-none})"
    RUN_HOURS=$(awk -v h="$REM" 'BEGIN{printf "%.2f", h*1.4+0.3}') \
      /harness/launch.sh "$ID" 1 vla_residual/run_t063.sh "$ALGO" "$SEED" "${EXTRA[@]}"
    n=$((n+1))
    while [ "$(cat "$OUT/runs/$ID/STATUS" 2>/dev/null)" = queued ]; do sleep 30; done
    sleep 90   # the GPU is now in use -> the next submitter sees another lowest free GPU
    flock -u 8
    G=$(cat "$OUT/runs/$ID/gpus" 2>/dev/null)
    if grep -q "REFUSE" "$OUT/runs/$ID/stdout.log" 2>/dev/null; then
      refused=$((refused+1))
      log "$ID refused on GPU $G -> resubmit"; [ $refused -gt 30 ] && { log "give up $BASE (refused $refused)"; break; }
      sleep 150; continue
    fi
    log "$ID running on GPU $G"
    wait_end "$ID"
    ST=$(cat "$OUT/runs/$ID/STATUS" 2>/dev/null); C1=$(last_ckpt "$BASE")
    log "$ID ended: $ST (ckpt step $C0 -> $C1)"
    [ "$ST" = done ] && break
    fails=$((fails+1))
    if [ "$C1" -gt "$C0" ]; then stuck=0; else stuck=$((stuck+1)); fi
    if grep -qiE "out of memory|OutOfMemoryError" "$OUT/runs/$ID/stdout.log" 2>/dev/null; then log "$ID: OOM"; fi
    if [ $fails -ge $MAX_FAIL ] || [ $stuck -ge 2 ]; then log "give up $BASE (fails $fails, no-progress $stuck)"; echo "$BASE" >> "$OUT/t063/GAVE_UP"; break; fi
    log "$ID failed -> resubmit (resume from step $C1)"; sleep 150
  done
done
log "chain done"
