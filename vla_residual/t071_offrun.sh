#!/usr/bin/env bash
# T071: continue one pi0 RoboTwin adjust_bottle(+DR) run from its update-27 checkpoint to update 30 (eval 128 held-out
# at update 30 = the train end; t059_train.py's check_progress evaluates at the last step) on physical GPU 2 ONLY,
# OUTSIDE the harness (human instruction 2026-12-11: GPU 0/1 = T070, GPU 4 = T072, GPU 3 never).
# Same procedure as the original runs' segment restarts: run_t069.sh (unchanged) with
#   RUN_ID=<new id>, T059_CKPT_ROOT=/workspace/data0/t071/ckpt_runs, T059_TOTAL=30, T059_RAY_ROOT=/workspace/data0/t071/r
# -> last_ckpt 27, resume_dir=.../global_step_27, RT_RESUME_STEP=27 (train seed stream as a segment resumed from 27),
#    max_epochs=min(36, 30)=30, checkpoint at 30, eval at 30. Same config (t063_grpo.yaml / t069_ppo.yaml), same seed.
# The source checkpoint is only READ: global_step_27 is copied (cp -a) into the new run's checkpoint dir first.
# Bookkeeping as t069_offrun.sh: /outputs/StochRL/runs/<run_id>/{git_sha,...,STATUS,stdout.log,metrics.json},
# one results.tsv row; gpu2.lock + harness /queue/locks/<uuid>.lock for the whole run; GPU memory < 1000 MiB under the
# locks, else exit 75 before anything is created. Attempts: at most 5, stop after 2 consecutive failed attempts
# without a new checkpoint. Budget: before a retry, stop if (T071 GPU-h logged + remaining est) > t071/BUDGET.
# metrics.json: t071_metrics.py (t059_metrics with TOTAL 30; run_t069's own metrics call is skipped).
# usage: RUN_HOURS=2 vla_residual/t071_offrun.sh <run_id> <gpu 2> <ppo|grpo> <seed> <hours est> <src global_step_27 dir>
set -uo pipefail
RUN_ID=${1:?run_id}; G=${2:?gpu}; ALGO=${3:?algo}; SEED=${4:?seed}; HOURS=${5:?hours est}; SRC=${6:?src ckpt}; shift 6
[ "$G" = 2 ] || { echo "[t071_offrun] GPU $G not allowed (GPU 2 only)" >&2; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
RUN_HOURS=${RUN_HOURS:-2}
P=/outputs/StochRL
T=$P/t071
OUT=$P/runs/$RUN_ID
OLOG=$T/offharness.log
CKR=/workspace/data0/t071/ckpt_runs
CKDIR=$CKR/$RUN_ID/rlinf_logs/$RUN_ID/checkpoints
START_STEP=27; TOTAL=30; MAX_FAIL=5
mkdir -p "$T"
log() { echo "[$(date -Is)] [offrun $RUN_ID gpu$G] $*" | tee -a "$T/chain.log"; }
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$G" | tr -dc '0-9'; }
last_ckpt() {
  local d
  for d in $(ls -d "$CKDIR"/global_step_* 2>/dev/null | sed -E 's/.*global_step_//' | sort -n -r); do
    [ -f "$CKDIR/global_step_$d/actor/dcp_checkpoint/.metadata" ] && \
      [ -f "$CKDIR/global_step_$d/actor/model_state_dict/full_weights.pt" ] && { echo "$d"; return; }
  done
  echo 0
}
all_h() { awk '$3=="end" {for(i=1;i<=NF;i++) if ($i ~ /^gpu_h=/) {split($i,a,"="); s+=a[2]}} END {printf "%.3f", s+0}' "$OLOG" 2>/dev/null; }
run_h() { awk -v id="$RUN_ID" '$2 ~ "^"id"-a[0-9]+$" && $3=="end" {for(i=1;i<=NF;i++) if ($i ~ /^gpu_h=/) {split($i,a,"="); s+=a[2]}} END {printf "%.3f", s+0}' "$OLOG" 2>/dev/null; }

[ -f "$SRC/actor/dcp_checkpoint/.metadata" ] && [ -f "$SRC/actor/model_state_dict/full_weights.pt" ] && \
  [ "$(basename "$SRC")" = "global_step_$START_STEP" ] || { echo "[t071_offrun] bad source checkpoint $SRC" >&2; exit 2; }

UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$G" | tr -d ' ')
exec 7>"$P/gpu$G.lock"; flock -n 7 || { echo "[t071_offrun] gpu$G.lock busy" >&2; exit 75; }
exec 6>"/queue/locks/$UUID.lock"; flock -n 6 || { echo "[t071_offrun] harness lock of GPU $G busy" >&2; exit 75; }
[ "$(used)" -lt 1000 ] || { echo "[t071_offrun] GPU $G in use ($(used) MiB)" >&2; exit 75; }

mkdir -p "$P/runs"
mkdir "$OUT" 2>/dev/null || { echo "run_id exists: $RUN_ID" >&2; exit 1; }
mkdir -p "$CKDIR"
[ -e "$CKDIR/global_step_$START_STEP" ] || cp -a "$SRC" "$CKDIR/global_step_$START_STEP"
echo "$SRC" > "$OUT/source_ckpt"
cd "$WT"
git rev-parse HEAD > "$OUT/git_sha" 2>/dev/null || echo no-git > "$OUT/git_sha"
git status --porcelain > "$OUT/git_dirty" 2>/dev/null || true
git diff HEAD --binary > "$OUT/patch.diff" 2>/dev/null || true
printf 'env=%s\nimage=%s\nproject=%s\ncwd=%s\ngpus_requested=%s\nrun_hours=%s\noffharness=1\nsource_ckpt=%s\n' \
  "offharness-gpu$G" "${IMAGE:-?}" StochRL "$PWD" 1 "$RUN_HOURS" "$SRC" > "$OUT/meta.txt"
printf '%q ' "$HERE/run_t069.sh" "$ALGO" "$SEED" "$@" > "$OUT/cmd.txt"
echo "$G" > "$OUT/gpus"
START=$(date +%s); date -Is > "$OUT/started_at"
echo running > "$OUT/STATUS"
DEADLINE=$(awk -v s="$START" -v h="$RUN_HOURS" 'BEGIN{printf "%d", s + h*3600}')

fails=0; stuck=0; att=0; RC=1; TIMEOUT=0
while true; do
  C0=$(last_ckpt)
  [ "$C0" -ge "$TOTAL" ] && { RC=0; break; }
  LEFT=$(( DEADLINE - $(date +%s) ))
  [ "$LEFT" -le 300 ] && { log "RUN_HOURS $RUN_HOURS reached at ckpt $C0"; RC=124; TIMEOUT=1; break; }
  if [ $att -gt 0 ]; then
    BUDGET=$(tr -dc '0-9.' < "$T/BUDGET"); U=$(all_h)
    REM=$(awk -v h="$HOURS" -v c="$C0" -v t=$TOTAL -v s=$START_STEP 'BEGIN{printf "%.2f", h*(t-c)/(t-s)+0.1}')
    if awk -v u="$U" -v h="$REM" -v b="$BUDGET" 'BEGIN{exit !(u+h>b)}'; then
      log "STOP: T071 GPU-h $U + remaining est $REM > cap $BUDGET (ckpt $C0)"; RC=7; break
    fi
  fi
  att=$((att+1)); TAG=$RUN_ID-a$att
  log "attempt $att: resume from step $C0, wall left ${LEFT}s"
  T0=$(date +%s)
  echo "$(date -Is) $TAG start gpu=$G (used $(used) MiB)" >> "$OLOG"
  CUDA_VISIBLE_DEVICES=$G RUN_ID=$RUN_ID RUN_DIR=$OUT T059_CKPT_ROOT=$CKR T059_TOTAL=$TOTAL \
    T059_RAY_ROOT=/workspace/data0/t071/r VR_SKIP_METRICS=1 \
    timeout --signal=TERM --kill-after=10m "$LEFT" "$HERE/run_t069.sh" "$ALGO" "$SEED" "$@" >> "$OUT/stdout.log" 2>&1 6>&- 7>&-
  RC=$?
  T1=$(date +%s)
  echo "$(date -Is) $TAG end gpu=$G rc=$RC wall_s=$((T1-T0)) gpu_h=$(awk -v s=$((T1-T0)) 'BEGIN{printf "%.3f", s/3600}')" >> "$OLOG"
  C1=$(last_ckpt)
  log "attempt $att ended rc=$RC (ckpt $C0 -> $C1)"
  [ $RC -eq 0 ] && [ "$C1" -ge "$TOTAL" ] && break
  [ $RC -eq 124 ] && { TIMEOUT=1; break; }
  fails=$((fails+1))
  if [ "$C1" -gt "$C0" ]; then stuck=0; else stuck=$((stuck+1)); fi
  grep -qiE "out of memory|OutOfMemoryError" "$OUT/stdout.log" && log "OOM seen in stdout.log"
  if [ $fails -ge $MAX_FAIL ] || [ $stuck -ge 2 ]; then log "give up (fails $fails, no-progress $stuck)"; RC=8; break; fi
  sleep 150
done
${T058_PY:-/workspace/data0/t058/venv/bin/python} "$HERE/t071_metrics.py" --run_dir "$OUT" --rc $RC --ckpt_dir "$CKDIR" \
  >> "$OUT/stdout.log" 2>&1 || true
ST=failed
[ $TIMEOUT = 1 ] && ST=timeout
[ "$(last_ckpt)" -ge "$TOTAL" ] && [ $RC -eq 0 ] && ST=done
END=$(date +%s); date -Is > "$OUT/ended_at"
echo "$ST" > "$OUT/STATUS"
GPU_H=$(awk -v h="$(run_h)" 'BEGIN { printf "%.2f", h }')
METRICS=$(tr -d '\n\t' < "$OUT/metrics.json" 2>/dev/null || echo "-")
{
  flock 9
  [ -s "$P/results.tsv" ] || printf 'run_id\tstatus\tgit_sha\tenv\tgpu_h\tended_at\tmetrics\n' >> "$P/results.tsv"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$RUN_ID" "$ST" "$(cut -c1-12 "$OUT/git_sha")" \
    "offharness-gpu$G" "$GPU_H" "$(cat "$OUT/ended_at")" "$METRICS" >> "$P/results.tsv"
} 9>>"$P/.results.lock"
log "$ST rc=$RC attempts=$att wall_s=$((END-START)) gpu_h=$GPU_H; results.tsv row added"
[ "$ST" = done ] && exit 0
exit $([ $RC -eq 0 ] && echo 1 || echo $RC)
