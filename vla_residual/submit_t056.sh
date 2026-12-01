#!/usr/bin/env bash
# T056 chain (one StochRL run at a time):
#   1. t056-sweep (stage 1, run_t056.sh sweep; writes /outputs/StochRL/t056/sweep_ko.md + sweep/sweep.json)
#   2. wait for the L1 decision: /outputs/StochRL/t056/GO containing a condition name R{5,8}S{15,20} (or R0S..)
#      -> t056-ou-s0 = run_t056.sh ou 0 <rho> <logstd> ;  /outputs/StochRL/t056/STOP -> end.
# Submit only when all hold (re-checked after a 20 s pause):
#   (a)+(c) the GPU the harness will give (lowest index with < 1000 MiB used) is 0 or 2
#           (GPU 1 = lab_UNITAS-RL: if only GPU 1 is free, wait; GPU 3+ forbidden),
#   (b)     no runs/t05[3-6]-*/STATUS is queued or running (a train->eval memory dip is not a free GPU).
# run_t056.sh refuses any GPU outside {0,2} (exit 3, before CUDA) -> resubmit as <run_id>-rN.
# A run failing with CUDA OOM (external process) is resubmitted once.
# Budget: cap 2.3 GPU-h = results.tsv t056-* gpu_h + T056_PRE_GPUH (checks outside the harness); skip if over.
# usage: T056_PRE_GPUH=<pre GPU-h> nohup setsid vla_residual/submit_t056.sh >> /outputs/StochRL/t056/chain.log 2>&1 &
set -uo pipefail
WT=$(cd "$(dirname "$0")/.." && pwd)
cd "$WT"
OUT=/outputs/StochRL
D=$OUT/t056
BUDGET=${T056_BUDGET:-2.3}
PRE=${T056_PRE_GPUH:?GPU-h spent on checks outside the harness}
EST_SWEEP=${T056_EST_SWEEP:-0.65}
EST_TRAIN=${T056_EST_TRAIN:-1.3}
mkdir -p "$D"

log() { echo "[$(date -Is)] $*"; }
lowest_free() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<1000 {print $1; exit}'; }
n_active() {
  local n=0 s
  for s in "$OUT"/runs/t05[3-6]-*/STATUS; do
    [ -f "$s" ] || continue
    grep -qE '^(queued|running)$' "$s" && n=$((n+1))
  done
  echo $n
}
ok_submit() {
  local lf; lf=$(lowest_free)
  { [ "$lf" = 0 ] || [ "$lf" = 2 ]; } && [ "$(n_active)" -eq 0 ]
}
used_gpuh() { awk -F'\t' -v pre="$PRE" '$1 ~ /^t056-/ {s+=$5} END {printf "%.2f", s+pre}' "$OUT/results.tsv" 2>/dev/null; }
wait_end() { while grep -qE '^(queued|running)$' "$OUT/runs/$1/STATUS" 2>/dev/null; do sleep 60; done; }

# submit_one <base id> <hours> <command...> ; sets LAST_ID / LAST_STATUS
submit_one() {
  local BASE=$1 HOURS=$2; shift 2
  local n=0 oom=0 ID U G
  LAST_ID=""; LAST_STATUS=skipped
  while true; do
    until ok_submit; do sleep 60; done
    sleep 20; ok_submit || continue
    U=$(used_gpuh)
    if awk -v u="$U" -v h="$HOURS" -v b="$BUDGET" 'BEGIN{exit !(u+h>b)}'; then
      log "SKIP $BASE: used $U + est $HOURS > cap $BUDGET"; echo "$BASE" >> "$D/SKIPPED"; return
    fi
    ID=$BASE; [ $n -gt 0 ] && ID=$BASE-r$n
    log "submit $ID (used $U GPU-h, est $HOURS, lowest free GPU $(lowest_free)): $*"
    RUN_HOURS=$(awk -v h="$HOURS" 'BEGIN{printf "%.2f", h*1.4+0.2}') /harness/launch.sh "$ID" 1 "$@"
    n=$((n+1))
    while [ "$(cat "$OUT/runs/$ID/STATUS" 2>/dev/null)" = queued ]; do sleep 30; done
    sleep 90
    G=$(cat "$OUT/runs/$ID/gpus" 2>/dev/null)
    if grep -q "REFUSE" "$OUT/runs/$ID/stdout.log" 2>/dev/null; then
      log "$ID refused on GPU $G -> resubmit"; [ $n -gt 20 ] && { log "give up $BASE"; return; }
      sleep 120; continue
    fi
    log "$ID running on GPU $G"
    wait_end "$ID"
    LAST_ID=$ID; LAST_STATUS=$(cat "$OUT/runs/$ID/STATUS" 2>/dev/null)
    log "$ID ended: $LAST_STATUS"
    if [ "$LAST_STATUS" = failed ] && [ $oom -eq 0 ] && \
       grep -qiE "out of memory|OutOfMemoryError" "$OUT/runs/$ID/stdout.log" 2>/dev/null; then
      log "$ID failed with OOM -> resubmit once"; oom=1; sleep 120; continue
    fi
    return
  done
}

log "T056 chain start (cap $BUDGET, pre $PRE)"
if [ -s "$D/sweep_ko.md" ] && [ -s "$D/sweep/sweep.json" ]; then
  log "sweep results already present -> skip t056-sweep"
else
  submit_one t056-sweep "$EST_SWEEP" vla_residual/run_t056.sh sweep
  if [ ! -s "$D/sweep_ko.md" ]; then log "no sweep_ko.md after t056-sweep ($LAST_STATUS) -> end"; exit 1; fi
fi
log "sweep done: $(grep -m1 '규칙상 제안' "$D/sweep_ko.md")"
log "waiting for $D/GO or $D/STOP"
until [ -e "$D/GO" ] || [ -e "$D/STOP" ]; do sleep 120; done
if [ -e "$D/STOP" ]; then log "STOP -> end"; exit 0; fi
C=$(grep -oE 'R[058]S(15|20)' "$D/GO" | head -1)
case $C in
  R0*) RHO=0.0 ;; R5*) RHO=0.5 ;; R8*) RHO=0.8 ;;
  *) log "GO has no condition name R{0,5,8}S{15,20}: '$(head -c 200 "$D/GO")' -> end"; exit 2 ;;
esac
case $C in *S15) LS=-1.5 ;; *S20) LS=-2.0 ;; esac
log "GO $C -> t056-ou-s0 rho $RHO logstd $LS"
submit_one t056-ou-s0 "$EST_TRAIN" vla_residual/run_t056.sh ou 0 "$RHO" "$LS"
log "chain done"
