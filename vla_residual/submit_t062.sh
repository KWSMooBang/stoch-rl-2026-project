#!/usr/bin/env bash
# T062 chain: RoboTwin residual runs (run_t062.sh), submitted in spec order, up to 3 StochRL t06x runs at once,
# one per GPU, physical GPUs {0,4,5} only (spec amendment, human instruction 2026-12-05; 1/2/3/6/7 never).
# Start a run only when fewer than 3 StochRL t06x runs are queued/running, and then
#   - harness: the GPU the harness will give (lowest index with < 1000 MiB used) is in T062_GPUS (0) and
#     `flock -n /outputs/StochRL/gpu<G>.lock` succeeds; else
#   - off-harness (L1 12-05: the harness never gives 4/5 because GPU 1-3 are free): GPU 4, then 5, with < 1000 MiB used,
#     its gpu<G>.lock and the harness's /queue/locks/<uuid>.lock free -> vla_residual/t062_offrun.sh (same run dir /
#     STATUS / results.tsv row as the harness, locks held for the whole run).
# run_t062.sh exits 3 before CUDA on any other GPU (the harness gave a GPU that got taken) -> resubmit as -rN
# after >= 2 min (refusals use no GPU-h).
# A failed run (OOM, Ray crash, timeout) is resubmitted as <base>-rN and resumes from the newest checkpoint
# (every 3 updates, /workspace/data0/t062/ckpt/<base>). Give up after MAX_FAIL (5) failures or 2 consecutive failures
# without a new checkpoint (T059/T060 rule).
# Each spec runs in its own background worker; the next spec's worker starts only after the previous one has its
# first attempt running (or gave up / was skipped), so submission order = spec order. Submissions are serialized by
# $OUT/t062/chain_submit.lock so two workers never race for the same free GPU.
# Gate: a spec with a gate file waits until that file exists (P2/P3: /outputs/StochRL/t062/GO_P2) before it starts.
# Budget: cap from /outputs/StochRL/t062/BUDGET (re-read before every submit). A submit is skipped when
#   used (results.tsv t062-*) + estimates of runs in flight ($OUT/t062/inflight/*) + this run's remaining estimate > cap.
# spec: <run_id>:<algo>:<seed>:<hours est>:<gate file or ->:<extra hydra overrides, comma-separated, or ->
# usage: nohup setsid vla_residual/submit_t062.sh "t062-ppo-s1:ppo:1:3.1:-:-" ... >> /outputs/StochRL/t062/chain.log 2>&1 &
set -uo pipefail
WT=$(cd "$(dirname "$0")/.." && pwd)
cd "$WT"
OUT=/outputs/StochRL
T=$OUT/t062
CK=/workspace/data0/t062/ckpt
MAX_FAIL=${MAX_FAIL:-5}
MAX_PAR=${MAX_PAR:-3}            # concurrent StochRL t06x runs (GPU-0-only rule: 1)
ALLOWED=" ${T062_GPUS:-0} "       # GPUs taken through the harness (it only ever gives the lowest free GPU)
OFF_GPUS=${T062_OFF_GPUS:-4 5}    # GPUs run outside the harness via t062_offrun.sh (L1 12-05; "" = none)
TOTAL=27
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
used_gpuh() { awk -F'\t' '$1 ~ /^t062-/ {s+=$5} END {printf "%.2f", s+0}' "$OUT/results.tsv" 2>/dev/null; }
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
  local BASE=$1 ALGO=$2 SEED=$3 HOURS=$4 XO=$5
  local EXTRA=(); [ "${XO:--}" != "-" ] && IFS=, read -r -a EXTRA <<< "$XO"
  local n=0 fails=0 stuck=0 G ID U C0 C1 REM BUDGET ST INF PICK MODE OP
  while true; do
    exec 8>"$T/chain_submit.lock"; flock 8
    until PICK=$(ok_submit) && [ -n "$PICK" ]; do sleep 60; done
    sleep 20; PICK=$(ok_submit); [ -n "$PICK" ] || { flock -u 8; continue; }
    read -r MODE G <<< "$PICK"
    BUDGET=$(tr -dc '0-9.' < "$T/BUDGET")
    U=$(used_gpuh); INF=$(inflight); C0=$(last_ckpt "$BASE")
    REM=$(awk -v h="$HOURS" -v c="$C0" -v t=$TOTAL 'BEGIN{printf "%.2f", h*(t-c)/t+0.1}')
    if awk -v u="$U" -v i="$INF" -v h="$REM" -v b="$BUDGET" 'BEGIN{exit !(u+i+h>b)}'; then
      log "SKIP $BASE: used $U + in flight $INF + remaining est $REM > cap $BUDGET (ckpt step $C0)"
      echo "$BASE" >> "$T/SKIPPED"; touch "$T/started/$BASE"; flock -u 8; return
    fi
    ID=$BASE; [ $n -gt 0 ] && ID=$BASE-r$n
    while [ -e "$OUT/runs/$ID" ]; do n=$((n+1)); ID=$BASE-r$n; done
    log "submit $ID ($([ "$MODE" = o ] && echo off-harness || echo harness) GPU $G; used $U, in flight $INF, remaining est $REM, resume from step $C0, extra: ${EXTRA[*]:-none})"
    echo "$REM" > "$T/inflight/$BASE"
    if [ "$MODE" = o ]; then
      RUN_HOURS=$(awk -v h="$REM" 'BEGIN{printf "%.2f", h*1.4+0.3}') setsid nohup \
        vla_residual/t062_offrun.sh "$ID" "$G" env T059_CKPT_ROOT=$CK T059_RAY_ROOT=/workspace/data0/t062/r \
        vla_residual/run_t062.sh "$ALGO" "$SEED" "${EXTRA[@]}" > "$T/offrun_$ID.log" 2>&1 &
      OP=$!
      while [ ! -e "$OUT/runs/$ID/STATUS" ] && kill -0 $OP 2>/dev/null; do sleep 5; done
      if [ ! -e "$OUT/runs/$ID/STATUS" ]; then   # lock / memory race lost before the run dir was made (exit 75)
        rm -f "$T/inflight/$BASE"; log "$ID off-harness start on GPU $G failed: $(tail -1 "$T/offrun_$ID.log")"
        flock -u 8; sleep 60; continue
      fi
    else
      RUN_HOURS=$(awk -v h="$REM" 'BEGIN{printf "%.2f", h*1.4+0.3}') \
        /harness/launch.sh "$ID" 1 env T059_CKPT_ROOT=$CK T059_RAY_ROOT=/workspace/data0/t062/r \
        vla_residual/run_t062.sh "$ALGO" "$SEED" "${EXTRA[@]}"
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

log "T062 chain start: $*"
PIDS=()
for spec in "$@"; do
  IFS=: read -r BASE ALGO SEED HOURS GATE XO <<< "$spec"
  if [ "${GATE:--}" != "-" ] && [ ! -e "$GATE" ]; then
    log "$BASE waits for gate file $GATE"
    until [ -e "$GATE" ]; do sleep 120; done
    log "gate $GATE present"
  fi
  rm -f "$T/started/$BASE"
  run_spec "$BASE" "$ALGO" "$SEED" "$HOURS" "$XO" &
  PIDS+=($!)
  until [ -e "$T/started/$BASE" ]; do sleep 30; done   # keep spec order
done
wait "${PIDS[@]}"
log "chain done"
