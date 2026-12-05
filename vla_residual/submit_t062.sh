#!/usr/bin/env bash
# T062 chain: RoboTwin residual runs (run_t062.sh), submitted in spec order, up to 3 StochRL t06x runs at once,
# one per GPU, physical GPUs {0,4,5} only (spec amendment, human instruction 2026-12-05; 1/2/3/6/7 never).
# Submit a run only when ALL hold:
#   (a) the GPU the harness will give (lowest index with < 1000 MiB used) is one of 0/4/5
#   (b) fewer than 3 StochRL t06x runs are queued/running
#   (c) `flock -n /outputs/StochRL/gpu<G>.lock` succeeds for that GPU (no out-of-harness job holds it)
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
ALLOWED=" ${T062_GPUS:-0 4 5} "   # GPU-0-only rule: T062_GPUS=0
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
# prints the GPU the harness will give when all submit conditions hold, else nothing
ok_submit() {
  local g; g=$(lowest_free)
  [ -n "$g" ] && [[ $ALLOWED == *" $g "* ]] && [ "$(n_active)" -lt "$MAX_PAR" ] && flock -n "$OUT/gpu$g.lock" true && echo "$g"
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
  local n=0 fails=0 stuck=0 G ID U C0 C1 REM BUDGET ST INF
  while true; do
    exec 8>"$T/chain_submit.lock"; flock 8
    until G=$(ok_submit) && [ -n "$G" ]; do sleep 60; done
    sleep 20; G=$(ok_submit); [ -n "$G" ] || { flock -u 8; continue; }
    BUDGET=$(tr -dc '0-9.' < "$T/BUDGET")
    U=$(used_gpuh); INF=$(inflight); C0=$(last_ckpt "$BASE")
    REM=$(awk -v h="$HOURS" -v c="$C0" -v t=$TOTAL 'BEGIN{printf "%.2f", h*(t-c)/t+0.1}')
    if awk -v u="$U" -v i="$INF" -v h="$REM" -v b="$BUDGET" 'BEGIN{exit !(u+i+h>b)}'; then
      log "SKIP $BASE: used $U + in flight $INF + remaining est $REM > cap $BUDGET (ckpt step $C0)"
      echo "$BASE" >> "$T/SKIPPED"; touch "$T/started/$BASE"; flock -u 8; return
    fi
    ID=$BASE; [ $n -gt 0 ] && ID=$BASE-r$n
    while [ -e "$OUT/runs/$ID" ]; do n=$((n+1)); ID=$BASE-r$n; done
    log "submit $ID (expected GPU $G; used $U, in flight $INF, remaining est $REM, resume from step $C0, extra: ${EXTRA[*]:-none})"
    echo "$REM" > "$T/inflight/$BASE"
    RUN_HOURS=$(awk -v h="$REM" 'BEGIN{printf "%.2f", h*1.4+0.3}') \
      /harness/launch.sh "$ID" 1 env T059_CKPT_ROOT=$CK T059_RAY_ROOT=/workspace/data0/t062/r \
      vla_residual/run_t062.sh "$ALGO" "$SEED" "${EXTRA[@]}"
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
