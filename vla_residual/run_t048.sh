#!/usr/bin/env bash
# T048 V_hat-score GRPO: E2 (GRPO, VLA-feature residual input; = t022-grpo-s0 / t030-grpo-s1,s2 config) with ONE change:
# the GRPO episode score R = 1[success] + lambda/16 sum_t p_t, p_t = 1 after success else V_hat_end(s_t)
# (env.train.vla_residual.vhat_score=True, lambda 0.5; vla_residual/core.py _vhat_score). Gate stays off (g = 1, E2).
# Logging-only extras (no effect on training):
#   env.eval.vla_residual.vhat_score=True    -> eval rewards unchanged, V_hat_end / p per held-out episode logged
#   env.train.vla_residual.log_rollouts=True -> $RUN_DIR/rollouts/rNNNN.npz (obs, u, outcome, score) for nsr8
#   runner.save_interval=9                   -> actor weights every 9 updates (t045_gradstats)
# After training: t045_metrics (nsr8, zero-adv fraction) -> metrics.json["t045"], t048_metrics -> metrics.json["t048"].
# usage: vla_residual/run_t048.sh <vscore|e2> <seed> [extra hydra overrides (smoke only)]
set -uo pipefail
COND=${1:?cond}; SEED=${2:?seed}; shift 2
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
# T048 GPU: physical GPU 0 only (task spec 2026-11-29). T048_GPU=1: human confirmed 2026-11-29 (GPU 0 blocked externally).
T048_GPU=${T048_GPU:-0}
if [ "${CUDA_VISIBLE_DEVICES:-none}" != "$T048_GPU" ]; then
  echo "[t048] REFUSE: CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}' (allowed: $T048_GPU)"; exit 3
fi
LAM=${T048_LAMBDA:-0.5}
export RUN_ID=${RUN_ID:-t048-$COND-s$SEED}
export RUN_DIR=${RUN_DIR:-/workspace/stochrl_t048/scratch/$RUN_ID}
mkdir -p "$RUN_DIR"
ln -sfn "${VR_ASSETS:-/workspace/stochrl_t042/maniskill_assets}" "$WT/third_party/RLinf/rlinf/envs/sim/maniskill/assets"
LOGX=(env.train.vla_residual.log_rollouts=True runner.save_interval=${T048_SAVE:-9})
VS=(env.train.vla_residual.vhat_score=True env.train.vla_residual.vhat_score_lambda=$LAM
    env.eval.vla_residual.vhat_score=True env.eval.vla_residual.vhat_score_lambda=$LAM)
case $COND in
  vscore) "$HERE/run.sh" grpo "$SEED" "${VS[@]}" "${LOGX[@]}" "$@" ;;
  e2)     "$HERE/run.sh" grpo "$SEED" "${LOGX[@]}" "$@" ;;
  *) echo "[t048] unknown cond $COND" >&2; exit 2 ;;
esac
RC=$?
PY=${T022_PY:-/workspace/StochRL/.claude/worktrees/repcritic/.venv/bin/python}
cd "$WT" && PYTHONPATH=$WT/third_party/RLinf:$WT CUDA_VISIBLE_DEVICES="" "$PY" -m vla_residual.t045_metrics \
  --run_dir "$RUN_DIR" || echo "[t048] t045_metrics failed (training rc $RC)" >&2
PYTHONPATH=$WT/third_party/RLinf:$WT CUDA_VISIBLE_DEVICES="" "$PY" -m vla_residual.t048_metrics \
  --run_dir "$RUN_DIR" || echo "[t048] t048_metrics failed (training rc $RC)" >&2
exit $RC
