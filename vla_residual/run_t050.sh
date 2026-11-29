#!/usr/bin/env bash
# T050: final residual GRPO / PPO runs for the report (E2/T022 settings; only training length and eval schedule change).
#   train : run.sh <algo> <seed> runner.max_epochs=66 runner.val_check_interval=11 runner.save_interval=11
#           (configs/t022_<algo>.yaml unchanged; 66 updates x 1024 decision slots ~ 300k sim steps; eval + ckpt at 11..66)
#   final : last checkpoint (global_step_66) evaluated with vla_residual/final_eval.py (RLinf eval path)
#           on the 128 held-out ids x pi0.5 noise rep 0,1 = 256 episodes
#   b0    : same final eval without a checkpoint (zero-init residual = B0), 256 episodes (no training)
#   metrics: make_metrics_t050.py -> $RUN_DIR/metrics.json
# usage: vla_residual/run_t050.sh <grpo|ppo> <seed> [extra hydra overrides (smoke only)]
#        vla_residual/run_t050.sh b0
#        vla_residual/run_t050.sh final <algo> <seed> <ckpt_dir> <out_dir> [reps]   (eval an existing checkpoint)
# env: T050_EPOCHS (default 66), T050_VAL (11), T050_SAVE (11) -- smoke only
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# human instruction: GPU 0 or 1 only (GPU 3 forbidden)
case "${CUDA_VISIBLE_DEVICES:-}" in
  0|1) ;;
  *) echo "[t050] REFUSE: CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}' (only physical GPU 0 or 1 allowed)" >&2; exit 3 ;;
esac
EPOCHS=${T050_EPOCHS:-66}; VAL=${T050_VAL:-11}; SAVE=${T050_SAVE:-11}
B0_DIR=${T050_B0_DIR:-/outputs/StochRL/t050/b0}

final_eval() {  # final_eval <algo> <seed> <ckpt_dir|-> <out_dir> <reps...>
  local algo=$1 seed=$2 ckpt=$3 out=$4; shift 4
  local rc=0 r extra
  for r in "$@"; do
    extra=(); [ "$ckpt" != - ] && extra=("runner.resume_dir=$ckpt")
    mkdir -p "$out/rep$r"; : > "$out/rep$r/eval_episodes.jsonl"
    echo "[t050] final eval algo=$algo seed=$seed ckpt=$ckpt rep=$r -> $out/rep$r"
    RUN_DIR=$out/rep$r RUN_ID=${RUN_ID:-t050}-fe$r VR_TMP_SUFFIX=_fe$r VR_SKIP_METRICS=1 \
      VR_ENTRY=$HERE/final_eval.py "$HERE/run.sh" "$algo" "$seed" \
      runner.logger.log_path="$out/rep$r/rlinf_logs" "${extra[@]}" env.eval.vla_residual.eval_noise_rep=$r \
      > "$out/rep$r/final_eval.log" 2>&1
    local rr=$?
    local n; n=$(wc -l < "$out/rep$r/eval_episodes.jsonl")
    echo "[t050]   rep=$r rc=$rr episodes=$n"; [ $rr -ne 0 ] || [ "$n" -ne 128 ] && rc=1
  done
  return $rc
}

MODE=${1:?mode}
case $MODE in
  b0)
    final_eval grpo 0 - "$B0_DIR" 0 1; exit $? ;;
  final)
    ALGO=${2:?algo}; SEED=${3:?seed}; CK=${4:?ckpt}; OUTD=${5:?out}; shift 5
    final_eval "$ALGO" "$SEED" "$CK" "$OUTD" "${@:-0}"; exit $? ;;
  grpo|ppo) ;;
  *) echo "[t050] unknown mode $MODE" >&2; exit 2 ;;
esac

ALGO=$MODE; SEED=${2:?seed}; shift 2
export RUN_ID=${RUN_ID:-t050-$ALGO-s$SEED}
export RUN_DIR=${RUN_DIR:-/workspace/stochrl_t050/scratch/$RUN_ID}
mkdir -p "$RUN_DIR"
echo "[t050] train $ALGO seed=$SEED epochs=$EPOCHS val=$VAL save=$SAVE run_dir=$RUN_DIR"
"$HERE/run.sh" "$ALGO" "$SEED" runner.max_epochs=$EPOCHS runner.val_check_interval=$VAL runner.save_interval=$SAVE "$@"
RC=$?
CK=$RUN_DIR/rlinf_logs/$RUN_ID/checkpoints/global_step_$EPOCHS
FRC=9
if [ $RC -eq 0 ] && [ -d "$CK/actor" ]; then
  date +%s > "$RUN_DIR/t_final_start"
  final_eval "$ALGO" "$SEED" "$CK" "$RUN_DIR/final" ${T050_FINAL_REPS:-0 1}; FRC=$?
  date +%s > "$RUN_DIR/t_final_end"
else
  echo "[t050] training rc=$RC or missing $CK -> no final eval" >&2
fi
PY=${T022_PY:-/workspace/StochRL/.claude/worktrees/repcritic/.venv/bin/python}
"$PY" "$HERE/make_metrics_t050.py" --run_dir "$RUN_DIR" --algo "$ALGO" --b0_dir "$B0_DIR" --rc $RC --final_rc $FRC || true
[ $RC -ne 0 ] && exit $RC
exit $FRC
