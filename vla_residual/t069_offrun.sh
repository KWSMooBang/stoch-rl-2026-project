#!/usr/bin/env bash
# T069: one pi0 residual training run on physical GPU 0, 1 or 2 OUTSIDE the harness (the harness hands out the lowest
# free GPU, so GPU 1/2 cannot be picked through it). Human instruction 2026-12-08: StochRL GPU 0/1/2, T069 on 0/1 (+2
# after the T068 chain); GPU 3 never. Mirrors /harness/launch.sh bookkeeping (as t062_offrun.sh) so check-runs.sh and
# results.tsv see it like a harness run:
#   /outputs/StochRL/runs/<run_id>/{git_sha,git_dirty,patch.diff,meta.txt,cmd.txt,STATUS,gpus,started_at,ended_at,
#   stdout.log,metrics.json}, STATUS running -> done/timeout/failed, one results.tsv row under .results.lock.
# Locks held for the WHOLE run (all attempts): /outputs/StochRL/gpu<G>.lock and the harness's /queue/locks/<uuid>.lock
# (the harness then never gives this GPU to another job). Both non-blocking; GPU memory < 1000 MiB re-checked under the
# locks; otherwise exit 75 before anything is created (the chain requeues the run).
# Attempts (as t063_offrun.sh): run_t069.sh resumes from the newest complete checkpoint; at most 5 attempts per run,
# stop after 2 consecutive failed attempts without a new checkpoint. RUN_HOURS (4.5) caps the run's total wall time.
# Budget: before a retry, stop if (all T069 GPU-h logged so far + this run's remaining estimate) > t069/BUDGET.
# GPU-h per attempt: /outputs/StochRL/t069/offharness.log ("<id>-a<k> start/end ... gpu_h=").
# usage: RUN_HOURS=4.5 vla_residual/t069_offrun.sh <run_id> <gpu 0|1|2> <ppo|grpo> <seed> <hours est>   (from the worktree)
set -uo pipefail
RUN_ID=${1:?run_id}; G=${2:?gpu}; ALGO=${3:?algo}; SEED=${4:?seed}; HOURS=${5:?hours est}; shift 5
case " 0 1 2 " in *" $G "*) ;; *) echo "[t069_offrun] GPU $G not allowed (0/1/2 only)" >&2; exit 2 ;; esac
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
RUN_HOURS=${RUN_HOURS:-4.5}
P=/outputs/StochRL
T=$P/t069
OUT=$P/runs/$RUN_ID
OLOG=$T/offharness.log
CKDIR=/workspace/data0/t069/ckpt_runs/$RUN_ID/rlinf_logs/$RUN_ID/checkpoints
TOTAL=27; MAX_FAIL=5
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

UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$G" | tr -d ' ')
exec 7>"$P/gpu$G.lock"; flock -n 7 || { echo "[t069_offrun] gpu$G.lock busy" >&2; exit 75; }
exec 6>"/queue/locks/$UUID.lock"; flock -n 6 || { echo "[t069_offrun] harness lock of GPU $G busy" >&2; exit 75; }
[ "$(used)" -lt 1000 ] || { echo "[t069_offrun] GPU $G in use ($(used) MiB)" >&2; exit 75; }

mkdir -p "$P/runs"
mkdir "$OUT" 2>/dev/null || { echo "run_id exists: $RUN_ID" >&2; exit 1; }
cd "$WT"
git rev-parse HEAD > "$OUT/git_sha" 2>/dev/null || echo no-git > "$OUT/git_sha"
git status --porcelain > "$OUT/git_dirty" 2>/dev/null || true
git diff HEAD --binary > "$OUT/patch.diff" 2>/dev/null || true
printf 'env=%s\nimage=%s\nproject=%s\ncwd=%s\ngpus_requested=%s\nrun_hours=%s\noffharness=1\n' \
  "offharness-gpu$G" "${IMAGE:-?}" StochRL "$PWD" 1 "$RUN_HOURS" > "$OUT/meta.txt"
printf '%q ' "$HERE/run_t069.sh" "$ALGO" "$SEED" > "$OUT/cmd.txt"
echo "$G" > "$OUT/gpus"
START=$(date +%s); date -Is > "$OUT/started_at"
echo running > "$OUT/STATUS"
DEADLINE=$(awk -v s="$START" -v h="$RUN_HOURS" 'BEGIN{printf "%d", s + h*3600}')

fails=0; stuck=0; att=0; RC=1; TIMEOUT=0
while true; do
  C0=$(last_ckpt)
  [ "$C0" -ge "$TOTAL" ] && { RC=0; break; }
  LEFT=$(( DEADLINE - $(date +%s) ))
  [ "$LEFT" -le 600 ] && { log "RUN_HOURS $RUN_HOURS reached at ckpt $C0"; RC=124; TIMEOUT=1; break; }
  if [ $att -gt 0 ]; then
    BUDGET=$(tr -dc '0-9.' < "$T/BUDGET"); U=$(all_h)
    REM=$(awk -v h="$HOURS" -v c="$C0" -v t=$TOTAL 'BEGIN{printf "%.2f", h*(t-c)/t+0.1}')
    if awk -v u="$U" -v h="$REM" -v b="$BUDGET" 'BEGIN{exit !(u+h>b)}'; then
      log "STOP: T069 GPU-h $U + remaining est $REM > cap $BUDGET (ckpt $C0)"; RC=7; break
    fi
  fi
  att=$((att+1)); TAG=$RUN_ID-a$att
  log "attempt $att: resume from step $C0, wall left ${LEFT}s"
  T0=$(date +%s)
  echo "$(date -Is) $TAG start gpu=$G (used $(used) MiB)" >> "$OLOG"
  CUDA_VISIBLE_DEVICES=$G RUN_ID=$RUN_ID RUN_DIR=$OUT \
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
