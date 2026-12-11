#!/usr/bin/env bash
# T070: one pi0.5 RoboTwin run on physical GPU 0 or 1 OUTSIDE the harness (as t069_offrun.sh). Human instruction
# 2026-12-08/12-11: StochRL GPU 0/1/2 (+4/5), T070 on 0 and 1 only; GPU 2 = T071, GPU 4 = T072, GPU 3 never.
# Mirrors /harness/launch.sh bookkeeping so check-runs.sh and results.tsv see it like a harness run:
#   /outputs/StochRL/runs/<run_id>/{git_sha,git_dirty,patch.diff,meta.txt,cmd.txt,STATUS,gpus,started_at,ended_at,
#   stdout.log,metrics.json}, STATUS running -> done/timeout/failed, one results.tsv row under .results.lock.
# Locks held for the WHOLE run (all attempts): /outputs/StochRL/gpu<G>.lock and the harness /queue/locks/<uuid>.lock.
# Both non-blocking; GPU memory < 1000 MiB checked under the locks; otherwise exit 75 before anything is created.
# Modes:
#   eval  <src = .../checkpoints/global_step_30>: run_t070.sh with T070_EVAL_CKPT=<src> (final_eval.py, held-out 128).
#         Done when final_eval_rlinf.json exists and the run's eval_episodes.jsonl has 128 seeds.
#   train <src = original run's .../checkpoints/global_step_27>: the step-27 directory is COPIED (cp -a; the source is
#         only read) to /workspace/data0/t070/ckpt/<run_id>/rlinf_logs/<run_id>/checkpoints/global_step_27, then
#         run_t070.sh resumes 27 -> 30 (held-out eval at 30, checkpoint at 30). Done when the step-30 checkpoint and a
#         128-seed eval exist. (Checkpoint 30 without an eval cannot happen: RLinf evaluates before saving; if it
#         ever does, one eval-only attempt of the own step-30 checkpoint is made.)
# Attempts: at most 5 per run; stop after 2 consecutive failed attempts without a new checkpoint (eval mode: 2
# consecutive failures). A retry first moves the previous attempt's episode logs to <name>.a<k>.jsonl (a retry starts
# again from the same step, so partial rows would mix). RUN_HOURS caps the run's wall time.
# Budget: before EVERY attempt, stop if (all T070 GPU-h logged so far + this attempt's estimate) > t070/BUDGET.
# GPU-h per attempt: /outputs/StochRL/t070/offharness.log ("<id>-a<k> start/end ... gpu_h=").
# usage: RUN_HOURS=1.5 vla_residual/t070_offrun.sh <run_id> <gpu 0|1> <eval|train> <ppo|grpo> <seed> <hours est> <src ckpt> [hydra overrides...]
set -uo pipefail
RUN_ID=${1:?run_id}; G=${2:?gpu}; MODE=${3:?mode}; ALGO=${4:?algo}; SEED=${5:?seed}; HOURS=${6:?hours est}; SRC=${7:?src ckpt}; shift 7
case " 0 1 " in *" $G "*) ;; *) echo "[t070_offrun] GPU $G not allowed (0/1 only)" >&2; exit 2 ;; esac
case $MODE in eval|train) ;; *) echo "[t070_offrun] bad mode $MODE" >&2; exit 2 ;; esac
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
RUN_HOURS=${RUN_HOURS:-1.5}
P=/outputs/StochRL
T=${T070_OUT:-$P/t070}
OUT=$P/runs/$RUN_ID
OLOG=$T/offharness.log
CKBASE=/workspace/data0/t070/ckpt
CKDIR=$CKBASE/$RUN_ID/rlinf_logs/$RUN_ID/checkpoints
TOTAL=${T070_TOTAL:-30}; MAX_FAIL=5; MIN_EVAL=${T070_MIN_EVAL:-128}   # smoke only: T070_TOTAL=28, T070_MIN_EVAL=4
mkdir -p "$T"
log() { echo "[$(date -Is)] [offrun $RUN_ID gpu$G] $*" | tee -a "$T/chain.log"; }
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$G" | tr -dc '0-9'; }
complete() { [ -f "$1/actor/dcp_checkpoint/.metadata" ] && [ -f "$1/actor/model_state_dict/full_weights.pt" ]; }
last_ckpt() {
  local d
  for d in $(ls -d "$CKDIR"/global_step_* 2>/dev/null | sed -E 's/.*global_step_//' | sort -n -r); do
    complete "$CKDIR/global_step_$d" && { echo "$d"; return; }
  done
  echo 0
}
n_eval() {   # distinct seeds in this run's eval log
  [ -f "$OUT/eval_episodes.jsonl" ] || { echo 0; return; }
  grep -o '"seed": [0-9]*' "$OUT/eval_episodes.jsonl" | sort -u | wc -l
}
is_done() {
  if [ "$MODE" = eval ]; then [ -s "$OUT/final_eval_rlinf.json" ] && [ "$(n_eval)" -ge "$MIN_EVAL" ]
  else [ "$(last_ckpt)" -ge "$TOTAL" ] && [ "$(n_eval)" -ge "$MIN_EVAL" ]; fi
}
all_h() { awk '$3=="end" {for(i=1;i<=NF;i++) if ($i ~ /^gpu_h=/) {split($i,a,"="); s+=a[2]}} END {printf "%.3f", s+0}' "$OLOG" 2>/dev/null; }
run_h() { awk -v id="$RUN_ID" '$2 ~ "^"id"-a[0-9]+$" && $3=="end" {for(i=1;i<=NF;i++) if ($i ~ /^gpu_h=/) {split($i,a,"="); s+=a[2]}} END {printf "%.3f", s+0}' "$OLOG" 2>/dev/null; }

complete "$SRC" || { echo "[t070_offrun] source checkpoint incomplete: $SRC" >&2; exit 2; }
UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$G" | tr -d ' ')
exec 7>"$P/gpu$G.lock"; flock -n 7 || { echo "[t070_offrun] gpu$G.lock busy" >&2; exit 75; }
exec 6>"/queue/locks/$UUID.lock"; flock -n 6 || { echo "[t070_offrun] harness lock of GPU $G busy" >&2; exit 75; }
[ "$(used)" -lt 1000 ] || { echo "[t070_offrun] GPU $G in use ($(used) MiB)" >&2; exit 75; }

mkdir -p "$P/runs"
mkdir "$OUT" 2>/dev/null || { echo "run_id exists: $RUN_ID" >&2; exit 1; }
cd "$WT"
git rev-parse HEAD > "$OUT/git_sha" 2>/dev/null || echo no-git > "$OUT/git_sha"
git status --porcelain > "$OUT/git_dirty" 2>/dev/null || true
git diff HEAD --binary > "$OUT/patch.diff" 2>/dev/null || true
printf 'env=%s\nimage=%s\nproject=%s\ncwd=%s\ngpus_requested=%s\nrun_hours=%s\noffharness=1\nmode=%s\nsrc_ckpt=%s\n' \
  "offharness-gpu$G" "${IMAGE:-?}" StochRL "$PWD" 1 "$RUN_HOURS" "$MODE" "$SRC" > "$OUT/meta.txt"
printf '%q ' "$HERE/run_t070.sh" "$ALGO" "$SEED" "$@" > "$OUT/cmd.txt"
echo "$G" > "$OUT/gpus"
START=$(date +%s); date -Is > "$OUT/started_at"
echo running > "$OUT/STATUS"
DEADLINE=$(awk -v s="$START" -v h="$RUN_HOURS" 'BEGIN{printf "%d", s + h*3600}')

if [ "$MODE" = train ] && [ ! -d "$CKDIR/global_step_27" ]; then
  mkdir -p "$CKDIR"
  cp -a "$SRC" "$CKDIR/global_step_27.tmp" && mv "$CKDIR/global_step_27.tmp" "$CKDIR/global_step_27"
  complete "$CKDIR/global_step_27" || { log "copy of $SRC failed"; }
  echo "$SRC" > "$OUT/src_ckpt.txt"
  log "copied $SRC -> $CKDIR/global_step_27"
fi
[ "$MODE" = eval ] && echo "$SRC" > "$OUT/src_ckpt.txt"

fails=0; stuck=0; att=0; RC=1; TIMEOUT=0
while true; do
  is_done && { RC=0; break; }
  C0=$(last_ckpt)
  LEFT=$(( DEADLINE - $(date +%s) ))
  [ "$LEFT" -le 300 ] && { log "RUN_HOURS $RUN_HOURS reached (ckpt $C0)"; RC=124; TIMEOUT=1; break; }
  BUDGET=$(tr -dc '0-9.' < "$T/BUDGET"); U=$(all_h)
  if awk -v u="$U" -v h="$HOURS" -v b="$BUDGET" 'BEGIN{exit !(u+h>b)}'; then
    log "STOP: T070 GPU-h $U + attempt est $HOURS > cap $BUDGET (ckpt $C0)"; RC=7; break
  fi
  att=$((att+1)); TAG=$RUN_ID-a$att
  if [ $att -gt 1 ]; then
    for f in train_episodes eval_episodes grpo_groups mem; do
      [ -f "$OUT/$f.jsonl" ] && mv "$OUT/$f.jsonl" "$OUT/$f.a$((att-1)).jsonl"
    done
    rm -f "$OUT/final_eval_rlinf.json"
  fi
  EV=()
  if [ "$MODE" = eval ]; then EV=(T070_EVAL_CKPT="$SRC")
  elif [ "$C0" -ge "$TOTAL" ]; then EV=(T070_EVAL_CKPT="$CKDIR/global_step_$C0"); log "ckpt $C0 without eval -> eval-only attempt"; fi
  log "attempt $att: mode $MODE, ckpt $C0, wall left ${LEFT}s ${EV[*]:-}"
  T0=$(date +%s)
  echo "$(date -Is) $TAG start gpu=$G (used $(used) MiB)" >> "$OLOG"
  env "${EV[@]}" CUDA_VISIBLE_DEVICES=$G RUN_ID=$RUN_ID RUN_DIR=$OUT T059_CKPT_ROOT=$CKBASE T059_RAY_ROOT=/workspace/data0/t070/r \
    T059_TOTAL=$TOTAL timeout --signal=TERM --kill-after=10m "$LEFT" "$HERE/run_t070.sh" "$ALGO" "$SEED" "$@" \
    >> "$OUT/stdout.log" 2>&1 6>&- 7>&-
  RC=$?
  T1=$(date +%s)
  echo "$(date -Is) $TAG end gpu=$G rc=$RC wall_s=$((T1-T0)) gpu_h=$(awk -v s=$((T1-T0)) 'BEGIN{printf "%.3f", s/3600}')" >> "$OLOG"
  C1=$(last_ckpt)
  log "attempt $att ended rc=$RC (ckpt $C0 -> $C1, eval seeds $(n_eval))"
  [ $RC -eq 0 ] && is_done && break
  [ $RC -eq 124 ] && { TIMEOUT=1; break; }
  fails=$((fails+1))
  if [ "$MODE" = train ] && [ "$C1" -gt "$C0" ]; then stuck=0; else stuck=$((stuck+1)); fi
  grep -qiE "out of memory|OutOfMemoryError" "$OUT/stdout.log" && log "OOM seen in stdout.log"
  if [ $fails -ge $MAX_FAIL ] || [ $stuck -ge 2 ]; then log "give up (fails $fails, no-progress $stuck)"; RC=8; break; fi
  sleep 150
done
ST=failed
[ $TIMEOUT = 1 ] && ST=timeout
is_done && [ $RC -eq 0 ] && ST=done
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
