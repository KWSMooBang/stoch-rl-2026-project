#!/usr/bin/env bash
# T046 exploration-noise reduction: E2 (GRPO, VLA-feature residual input; = t022-grpo-s0 / t030-grpo-s1,s2 config)
# with ONE change: the initial per-dimension residual log std (actor.model.vr_init.init_logstd; still a learned,
# state-free parameter). Chosen in stage 1 (/outputs/StochRL/t046/plan_ko.md). Logging-only extras (no effect on
# training): T045 rollout logs + save_interval 9 (for t045_metrics: train success, zero-adv fraction, nsr8) and
# VR_LOG_LOGSTD=1 (log std per weight version -> $RUN_DIR/logstd.jsonl, merged into metrics.json["t046"]).
# usage: vla_residual/run_t046.sh <noise|e2> <seed> [extra hydra overrides (smoke only)]
set -uo pipefail
COND=${1:?cond}; SEED=${2:?seed}; shift 2
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
# human instruction (2026-11-29): T046 runs on physical GPU 0 ONLY (GPU 1 and 3 forbidden).
if [ "${CUDA_VISIBLE_DEVICES:-none}" != 0 ]; then
  echo "[t046] REFUSE: CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}' (allowed: 0)"; exit 3
fi
LOGSTD=${T046_LOGSTD:-[-2.0,-2.0,-2.0,-2.0,-2.0,-2.0,-2.0]}   # stage-1 choice, 7 values: arm x6, gripper
export RUN_ID=${RUN_ID:-t046-$COND-s$SEED}
export RUN_DIR=${RUN_DIR:-/workspace/stochrl_t046/scratch/$RUN_ID}
export VR_LOG_LOGSTD=1
mkdir -p "$RUN_DIR"
ln -sfn "${VR_ASSETS:-/workspace/stochrl_t042/maniskill_assets}" "$WT/third_party/RLinf/rlinf/envs/sim/maniskill/assets"
LOGX=(env.train.vla_residual.log_rollouts=True runner.save_interval=${T046_SAVE:-9})
case $COND in
  noise) "$HERE/run.sh" grpo "$SEED" "actor.model.vr_init.init_logstd=$LOGSTD" "${LOGX[@]}" "$@" ;;
  e2)    "$HERE/run.sh" grpo "$SEED" "${LOGX[@]}" "$@" ;;
  *) echo "[t046] unknown cond $COND" >&2; exit 2 ;;
esac
RC=$?
PY=${T022_PY:-/workspace/StochRL/.claude/worktrees/repcritic/.venv/bin/python}
cd "$WT" && PYTHONPATH=$WT/third_party/RLinf:$WT CUDA_VISIBLE_DEVICES="" "$PY" -m vla_residual.t045_metrics \
  --run_dir "$RUN_DIR" || echo "[t046] t045_metrics failed (training rc $RC)" >&2
PYTHONPATH=$WT/third_party/RLinf:$WT CUDA_VISIBLE_DEVICES="" "$PY" -m vla_residual.t046_metrics \
  --run_dir "$RUN_DIR" || echo "[t046] t046_metrics failed (training rc $RC)" >&2
exit $RC
