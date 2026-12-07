#!/usr/bin/env bash
# T067: copy of t062_offrun.sh for physical GPU 0 only (human instruction 2026-12-07: off-harness GPU 0 allowed when the
# harness cannot hand out GPU 0 for a long time). Same run dir, STATUS, locks and results.tsv row. T062 header follows.
# T062: one training run on physical GPU 4 or 5 OUTSIDE the harness (spec amendment + L1 12-05: the harness hands out
# the lowest free GPU, which is always <= 3, so GPU 4/5 never come from it). Mirrors /harness/launch.sh phase 1+2 so
# check-runs.sh / results.tsv see it like a harness run:
#   /outputs/StochRL/runs/<run_id>/{git_sha,git_dirty,patch.diff,meta.txt,cmd.txt,STATUS,gpus,started_at,ended_at,
#   stdout.log}, timeout RUN_HOURS (TERM, kill after 10 min), STATUS done/timeout/failed, one results.tsv row
#   (run_id status git_sha env gpu_h ended_at metrics) under .results.lock; meta.txt has offharness=1.
# GPU locks held for the whole run: /outputs/StochRL/gpu<G>.lock (T062/T063/T064 protocol) and the harness's own
# /queue/locks/<uuid>.lock (so the harness never gives this GPU to another job meanwhile). Both taken non-blocking,
# with GPU memory < 1000 MiB re-checked under the locks; otherwise exit 75 before anything is created.
# GPU-h also appended to /outputs/StochRL/t062/offharness.log.
# usage: RUN_HOURS=<h> vla_residual/t062_offrun.sh <run_id> <gpu 4|5> <command...>     (run from the worktree)
set -uo pipefail
RUN_ID=${1:?run_id}; G=${2:?gpu}; shift 2
case " 0 " in *" $G "*) ;; *) echo "[t067_offrun] GPU $G not allowed (GPU 0 only)" >&2; exit 2 ;; esac
RUN_HOURS=${RUN_HOURS:-12}
P=/outputs/StochRL
OUT=$P/runs/$RUN_ID
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$G" | tr -dc '0-9'; }
UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$G" | tr -d ' ')
exec 7>"$P/gpu$G.lock"; flock -n 7 || { echo "[t067_offrun] gpu$G.lock busy" >&2; exit 75; }
exec 6>"/queue/locks/$UUID.lock"; flock -n 6 || { echo "[t067_offrun] harness lock of GPU $G busy" >&2; exit 75; }
[ "$(used)" -lt 1000 ] || { echo "[t067_offrun] GPU $G in use ($(used) MiB)" >&2; exit 75; }

mkdir -p "$P/runs"
mkdir "$OUT" 2>/dev/null || { echo "run_id exists: $RUN_ID" >&2; exit 1; }
git rev-parse HEAD > "$OUT/git_sha" 2>/dev/null || echo no-git > "$OUT/git_sha"
git status --porcelain > "$OUT/git_dirty" 2>/dev/null || true
git diff HEAD --binary > "$OUT/patch.diff" 2>/dev/null || true
printf 'env=%s\nimage=%s\nproject=%s\ncwd=%s\ngpus_requested=%s\nrun_hours=%s\noffharness=1\n' \
  "${ENV_NAME:-?}" "${IMAGE:-?}" StochRL "$PWD" 1 "$RUN_HOURS" > "$OUT/meta.txt"
printf '%q ' "$@" > "$OUT/cmd.txt"
export CUDA_VISIBLE_DEVICES=$G RUN_ID RUN_DIR=$OUT
echo "$G" > "$OUT/gpus"
START=$(date +%s); date -Is > "$OUT/started_at"
echo running > "$OUT/STATUS"
echo "$(date -Is) $RUN_ID start gpu=$G (offrun)" >> "$P/t067/offharness.log"
timeout --signal=TERM --kill-after=10m "${RUN_HOURS}h" "$@" > "$OUT/stdout.log" 2>&1
RC=$?
case $RC in 0) ST=done ;; 124) ST=timeout ;; *) ST=failed ;; esac
END=$(date +%s); date -Is > "$OUT/ended_at"
echo "$ST" > "$OUT/STATUS"
GPU_H=$(awk -v s="$START" -v e="$END" 'BEGIN { printf "%.2f", (e - s) / 3600 }')
METRICS=$(tr -d '\n\t' < "$OUT/metrics.json" 2>/dev/null || echo "-")
{
  flock 9
  [ -s "$P/results.tsv" ] || printf 'run_id\tstatus\tgit_sha\tenv\tgpu_h\tended_at\tmetrics\n' >> "$P/results.tsv"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$RUN_ID" "$ST" "$(cut -c1-12 "$OUT/git_sha")" \
    "${ENV_NAME:-?}" "$GPU_H" "$(cat "$OUT/ended_at")" "$METRICS" >> "$P/results.tsv"
} 9>>"$P/.results.lock"
echo "$(date -Is) $RUN_ID end gpu=$G status=$ST rc=$RC wall_s=$((END-START)) gpu_h=$GPU_H (offrun)" >> "$P/t067/offharness.log"
exit $RC
