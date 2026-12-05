#!/usr/bin/env bash
# T065 chain (copy of submit_t062.sh; T062 files untouched while its chain runs): continue 6 RoboTwin runs from their
# step-27 checkpoints (copied beforehand into /workspace/data0/t065/ckpt/<run_id>) to step 54, evals at 36 / 45 / 54.
# Same GPU rules as T062 (spec amendment 2026-12-05): GPU 0 through the harness, GPU 4/5 off-harness
# (t065_offrun.sh), at most 3 StochRL t06x runs at once (T062 + T065 together: n_active counts runs/t06*), never 1/2/3/6/7.
# Submissions are serialized with the T062 chain through the SAME lock (/outputs/StochRL/t062/chain_submit.lock).
# T062 first: the first spec is gated on /outputs/StochRL/t062/started/t062-grpo-sig05-s1 (all T062 specs started).
# Budget: /outputs/StochRL/t065/BUDGET (21 GPU-h, separate from T062), used = results.tsv t065-* + in flight.
# Retries: as T062 (resume from the newest ckpt; 5 failures or 2 consecutive without a new ckpt -> give up).
# spec: <run_id>:<algo>:<seed>:<hours est per 27 updates>:<gate file or ->:<original run id>
# usage: nohup setsid vla_residual/submit_t065.sh "t065-ppo-s1-u54:ppo:1:3.45:-:t062-ppo-s1" ... >> /outputs/StochRL/t065/chain.log 2>&1 &
set -uo pipefail
WT=$(cd "$(dirname "$0")/.." && pwd)
cd "$WT"
OUT=/outputs/StochRL
T=$OUT/t065
SUBLOCK=$OUT/t062/chain_submit.lock   # shared with the T062 chain
CK=/workspace/data0/t065/ckpt
MAX_FAIL=${MAX_FAIL:-5}
MAX_PAR=${MAX_PAR:-3}            # concurrent StochRL t06x runs (GPU-0-only rule: 1)
ALLOWED=" ${T062_GPUS:-0} "       # GPUs taken through the harness (it only ever gives the lowest free GPU)
OFF_GPUS=${T062_OFF_GPUS:-4 5}    # GPUs run outside the harness via t062_offrun.sh (L1 12-05; "" = none)
TOTAL=54
START=27   # every run starts from a copied step-27 checkpoint
mkdir -p "$T/inflight" "$T/started"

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
# prints "h <gpu>" (harness will give an allowed GPU) or "o <gpu>" (GPU 4/5 free for an off-harness run) when all
# submit conditions hold, else nothing. Harness first (GPU 0), then 4, then 5.
ok_submit() {
  [ "$(n_active)" -lt "$MAX_PAR" ] || return 0
  local g u uuid; g=$(lowest_free)
  if [ -n "$g" ] && [[ $ALLOWED == *" $g "* ]] && flock -n "$OUT/gpu$g.lock" true; then echo "h $g"; return 0; fi
  for g in $OFF_GPUS; do
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" | tr -dc '0-9')
    uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$g" | tr -d ' ')
    [ "$u" -lt 1000 ] && flock -n "$OUT/gpu$g.lock" true && flock -n "/queue/locks/$uuid.lock" true && { echo "o $g"; return 0; }
  done
  return 0
}
used_gpuh() { awk -F'\t' '$1 ~ /^t065-/ {s+=$5} END {printf "%.2f", s+0}' "$OUT/results.tsv" 2>/dev/null; }
inflight() { cat "$T"/inflight/* 2>/dev/null | awk '{s+=$1} END {printf "%.2f", s+0}'; }
last_ckpt() {
  local d
  for d in $(ls -d "$CK/$1/rlinf_logs/$1/checkpoints"/global_step_* 2>/dev/null | sed -E 's/.*global_step_//' | sort -n -r); do
    [ -n "$(ls -A "$CK/$1/rlinf_logs/$1/checkpoints/global_step_$d/actor" 2>/dev/null)" ] && { echo "$d"; return; }
  done
  echo 0
}
wait_end() { while grep -qE '^(queued|running)$' "$OUT/runs/$1/STATUS" 2>/dev/null; do sleep 60; done; }

run_spec() {   # one spec: submit, wait, resubmit on failure. Marks $T/started/<base> once its first attempt runs.
  local BASE=$1 ALGO=$2 SEED=$3 HOURS=$4 ORIG=$5
  local EXTRA=()
  local n=0 fails=0 stuck=0 G ID U C0 C1 REM RH BUDGET ST INF PICK MODE OP
  while true; do
    exec 8>"$SUBLOCK"; flock 8
    until PICK=$(ok_submit) && [ -n "$PICK" ]; do sleep 60; done
    sleep 20; PICK=$(ok_submit); [ -n "$PICK" ] || { flock -u 8; continue; }
    read -r MODE G <<< "$PICK"
    BUDGET=$(tr -dc '0-9.' < "$T/BUDGET")
    U=$(used_gpuh); INF=$(inflight); C0=$(last_ckpt "$BASE")
    [ "$C0" -ge $START ] || { log "SKIP $BASE: no step-$START checkpoint in $CK/$BASE"; echo "$BASE" >> "$T/SKIPPED"; touch "$T/started/$BASE"; flock -u 8; return; }
    REM=$(awk -v h="$HOURS" -v c="$C0" -v t=$TOTAL -v s=$START 'BEGIN{printf "%.2f", h*(t-c)/(t-s)+0.1}')
    RH=$(awk -v c="$C0" -v t=$TOTAL -v s=$START 'BEGIN{r=4.5*(t-c)/(t-s); if (r<1) r=1; printf "%.2f", r}')   # spec: RUN_HOURS 4.5 per run
    if awk -v u="$U" -v i="$INF" -v h="$REM" -v b="$BUDGET" 'BEGIN{exit !(u+i+h>b)}'; then
      log "SKIP $BASE: used $U + in flight $INF + remaining est $REM > cap $BUDGET (ckpt step $C0)"
      echo "$BASE" >> "$T/SKIPPED"; touch "$T/started/$BASE"; flock -u 8; return
    fi
    ID=$BASE; [ $n -gt 0 ] && ID=$BASE-r$n
    while [ -e "$OUT/runs/$ID" ]; do n=$((n+1)); ID=$BASE-r$n; done
    log "submit $ID ($([ "$MODE" = o ] && echo off-harness || echo harness) GPU $G; used $U, in flight $INF, remaining est $REM, resume from step $C0, extra: ${EXTRA[*]:-none})"
    echo "$REM" > "$T/inflight/$BASE"
    if [ "$MODE" = o ]; then
      RUN_HOURS=$RH setsid nohup \
        vla_residual/t065_offrun.sh "$ID" "$G" env T059_CKPT_ROOT=$CK T059_RAY_ROOT=/workspace/data0/t065/r \
        T059_TOTAL=$TOTAL T065_ORIG_RUN_DIR=$OUT/runs/$ORIG vla_residual/run_t065.sh "$ALGO" "$SEED" "${EXTRA[@]}" > "$T/offrun_$ID.log" 2>&1 &
      OP=$!
      while [ ! -e "$OUT/runs/$ID/STATUS" ] && kill -0 $OP 2>/dev/null; do sleep 5; done
      if [ ! -e "$OUT/runs/$ID/STATUS" ]; then   # lock / memory race lost before the run dir was made (exit 75)
        rm -f "$T/inflight/$BASE"; log "$ID off-harness start on GPU $G failed: $(tail -1 "$T/offrun_$ID.log")"
        flock -u 8; sleep 60; continue
      fi
    else
      RUN_HOURS=$RH \
        /harness/launch.sh "$ID" 1 env T059_CKPT_ROOT=$CK T059_RAY_ROOT=/workspace/data0/t065/r \
        T059_TOTAL=$TOTAL T065_ORIG_RUN_DIR=$OUT/runs/$ORIG vla_residual/run_t065.sh "$ALGO" "$SEED" "${EXTRA[@]}"
    fi
    n=$((n+1))
    while [ "$(cat "$OUT/runs/$ID/STATUS" 2>/dev/null)" = queued ]; do sleep 30; done
    sleep 90   # the GPU is now in use -> the next worker sees another lowest free GPU
    flock -u 8
    G=$(cat "$OUT/runs/$ID/gpus" 2>/dev/null)
    if grep -q "REFUSE" "$OUT/runs/$ID/stdout.log" 2>/dev/null; then
      rm -f "$T/inflight/$BASE"
      log "$ID refused on GPU $G -> resubmit after 2 min"; [ $n -gt 30 ] && { log "give up $BASE (refusals)"; touch "$T/started/$BASE"; return; }
      sleep 150; continue
    fi
    log "$ID running on GPU $G"
    touch "$T/started/$BASE"
    wait_end "$ID"
    rm -f "$T/inflight/$BASE"
    ST=$(cat "$OUT/runs/$ID/STATUS" 2>/dev/null); C1=$(last_ckpt "$BASE")
    log "$ID ended: $ST (ckpt step $C0 -> $C1)"
    [ "$ST" = done ] && return
    fails=$((fails+1))
    if [ "$C1" -gt "$C0" ]; then stuck=0; else stuck=$((stuck+1)); fi
    if grep -qiE "out of memory|OutOfMemoryError" "$OUT/runs/$ID/stdout.log" 2>/dev/null; then log "$ID: OOM"; fi
    if [ $fails -ge $MAX_FAIL ] || [ $stuck -ge 2 ]; then
      log "give up $BASE (fails $fails, no-progress $stuck)"; echo "$BASE" >> "$T/GAVE_UP"; return
    fi
    log "$ID failed -> resubmit (resume from step $C1)"; sleep 120
  done
}

log "T065 chain start: $*"
PIDS=()
for spec in "$@"; do
  IFS=: read -r BASE ALGO SEED HOURS GATE ORIG <<< "$spec"
  if [ "${GATE:--}" != "-" ] && [ ! -e "$GATE" ]; then
    log "$BASE waits for gate file $GATE"
    until [ -e "$GATE" ]; do sleep 120; done
    log "gate $GATE present"
  fi
  rm -f "$T/started/$BASE"
  run_spec "$BASE" "$ALGO" "$SEED" "$HOURS" "$ORIG" &
  PIDS+=($!)
  until [ -e "$T/started/$BASE" ]; do sleep 30; done   # keep spec order
done
wait "${PIDS[@]}"
log "chain done"
