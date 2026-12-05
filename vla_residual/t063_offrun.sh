#!/usr/bin/env bash
# T063: run a residual training run OUTSIDE the harness on GPU 4 or 5 (human approval 2026-12-05; L1: the harness
# never offers 4/5 while GPU 3 sits idle). GPU 3 is never used. Harness-like bookkeeping so check-runs sees it:
#   RUN_DIR=/outputs/StochRL/runs/<run_id> with STATUS (running/done/failed), git_sha, gpus, stdout.log,
#   metrics.json (run_t063.sh -> t059_metrics.py), GPU-h per attempt in /outputs/StochRL/t063/offharness.log,
#   one results.tsv line at the end (env = offharness-gpu<N>).
# Attempts: each attempt = t063_offharness.sh (GPU 4/5 with >= 20 GB free, its gpu<N>.lock held for the whole attempt)
# running run_t063.sh, which resumes from the newest checkpoint. Max 5 attempts; stop after 2 consecutive failed
# attempts without a new checkpoint. Budget: stop when off-harness run GPU-h + remaining estimate > BUDGET.
# Submit lock: /outputs/StochRL/t062/chain_submit.lock is tried for 120 s around GPU selection (T062 workers hold it
# while they wait for a harness GPU, which can be forever); the gpu<N>.lock is what excludes other jobs.
# usage: nohup setsid vla_residual/t063_offrun.sh <run_id> <algo> <seed> <hours est> [hydra overrides...] \
#          >> /outputs/StochRL/t063/offrun.log 2>&1 &
set -uo pipefail
ID=${1:?run_id}; ALGO=${2:?algo}; SEED=${3:?seed}; HOURS=${4:?hours}; shift 4
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
OUT=/outputs/StochRL
RD=$OUT/runs/$ID
CKDIR=/workspace/data0/t063/ckpt_runs/$ID/rlinf_logs/$ID/checkpoints
OLOG=$OUT/t063/offharness.log
TOTAL=27; MAX_FAIL=5
log() { echo "[$(date -Is)] $*"; }
last_ckpt() {
  local d
  for d in $(ls -d "$CKDIR"/global_step_* 2>/dev/null | sed -E 's/.*global_step_//' | sort -n -r); do
    [ -f "$CKDIR/global_step_$d/actor/dcp_checkpoint/.metadata" ] && \
      [ -f "$CKDIR/global_step_$d/actor/model_state_dict/full_weights.pt" ] && { echo "$d"; return; }
  done
  echo 0
}
used_h() { awk -v id="$ID" '$2 ~ "^"id"-a[0-9]+$" && $3=="end" {for(i=1;i<=NF;i++) if ($i ~ /^gpu_h=/) {split($i,a,"="); s+=a[2]}} END {printf "%.3f", s+0}' "$OLOG" 2>/dev/null; }

mkdir -p "$RD"
git -C "$WT" rev-parse HEAD > "$RD/git_sha" 2>/dev/null || true
echo running > "$RD/STATUS"
date -Is > "$RD/started_at"
T0=$(date +%s); fails=0; stuck=0; att=0; RC=1
while true; do
  C0=$(last_ckpt)
  [ "$C0" -ge "$TOTAL" ] && { RC=0; break; }
  BUDGET=$(tr -dc '0-9.' < "$OUT/t063/BUDGET"); U=$(used_h)
  REM=$(awk -v h="$HOURS" -v c="$C0" -v t=$TOTAL 'BEGIN{printf "%.2f", h*(t-c)/t+0.1}')
  if awk -v u="$U" -v h="$REM" -v b="$BUDGET" 'BEGIN{exit !(u+h>b)}'; then
    log "STOP $ID: used $U + remaining est $REM > cap $BUDGET (ckpt $C0)"; RC=7; break
  fi
  att=$((att+1)); TAG=$ID-a$att
  log "attempt $att ($TAG): resume from step $C0, used $U GPU-h, remaining est $REM"
  exec 8>"$OUT/t062/chain_submit.lock"; GOT=0; flock -w 120 8 && GOT=1
  log "submit lock: $([ $GOT = 1 ] && echo held || echo 'not obtained in 120 s, going on (gpu lock excludes)')"
  T063_GPUS="4 5" RUN_ID=$ID RUN_DIR=$RD timeout "$(awk -v h="$REM" 'BEGIN{printf "%d", (h*1.4+0.3)*3600}')" \
    "$HERE/t063_offharness.sh" "$TAG" "$HERE/run_t063.sh" "$ALGO" "$SEED" "$@" >> "$RD/stdout.log" 2>&1 8>&- &
  CH=$!
  until grep -q "$TAG start" "$OLOG" 2>/dev/null || ! kill -0 $CH 2>/dev/null; do sleep 10; done
  grep "$TAG start" "$OLOG" | tail -1 | grep -o 'gpu=[0-9]*' | cut -d= -f2 > "$RD/gpus"
  log "$TAG started on GPU $(cat "$RD/gpus" 2>/dev/null)"
  sleep 60; [ $GOT = 1 ] && flock -u 8; exec 8>&-
  wait $CH; RC=$?
  C1=$(last_ckpt)
  log "$TAG ended rc=$RC (ckpt $C0 -> $C1)"
  [ $RC -eq 0 ] && [ "$C1" -ge "$TOTAL" ] && break
  fails=$((fails+1))
  if [ "$C1" -gt "$C0" ]; then stuck=0; else stuck=$((stuck+1)); fi
  grep -qiE "out of memory|OutOfMemoryError" "$RD/stdout.log" && log "$TAG: OOM seen in stdout.log"
  if [ $fails -ge $MAX_FAIL ] || [ $stuck -ge 2 ]; then log "give up $ID (fails $fails, no-progress $stuck)"; RC=8; break; fi
  sleep 150
done
ST=failed; [ $RC -eq 0 ] && [ "$(last_ckpt)" -ge "$TOTAL" ] && ST=done
GPUH=$(used_h)
date -Is > "$RD/ended_at"
echo "$ST" > "$RD/STATUS"
M=$(tr -d '\n' < "$RD/metrics.json" 2>/dev/null); [ -n "$M" ] || M=-
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$ID" "$ST" "$(cut -c1-12 "$RD/git_sha")" "offharness-gpu$(cat "$RD/gpus" 2>/dev/null)" \
  "$(awk -v h="$GPUH" 'BEGIN{printf "%.2f", h}')" "$(cat "$RD/ended_at")" "$M" >> "$OUT/results.tsv"
log "$ID $ST, GPU-h $GPUH, wall $(( $(date +%s) - T0 )) s; results.tsv line added"
