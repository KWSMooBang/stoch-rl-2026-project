#!/usr/bin/env bash
# T049 max-V score GRPO: E2 (GRPO, VLA-feature residual input; = t022-grpo-s0 / t030-grpo-s1,s2 config) with ONE change:
# the GRPO episode score R = 1 if success else max_t V_hat_end(s_t)
# (env.train.vla_residual.vhat_score=True, vhat_score_mode=max; vla_residual/core.py _vmax_score). Gate off (g = 1, E2).
# Logging-only extras (no effect on training):
#   env.eval.vla_residual.vhat_score=True (mode max) -> eval rewards unchanged, max / mean V_hat_end per held-out episode
#   env.train.vla_residual.log_rollouts=True -> $RUN_DIR/rollouts/rNNNN.npz (obs, u, outcome, score) for nsr8
#   runner.save_interval=9                   -> actor weights every 9 updates (t045_gradstats)
# After training: t045_metrics -> metrics.json["t045"], t049_metrics -> metrics.json["t049"].
# usage: vla_residual/run_t049.sh <vmax> <seed> [extra hydra overrides (smoke only)]
set -uo pipefail
COND=${1:?cond}; SEED=${2:?seed}; shift 2
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
# T049 GPU: physical GPU 0 or 1 only (task spec 2026-11-29; GPU 3 forbidden). run.sh enforces the same.
case "${CUDA_VISIBLE_DEVICES:-none}" in
  0|1) ;;
  *) echo "[t049] REFUSE: CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}' (allowed: 0 or 1)"; exit 3 ;;
esac
export RUN_ID=${RUN_ID:-t049-$COND-s$SEED}
export RUN_DIR=${RUN_DIR:-/workspace/stochrl_t049/scratch/$RUN_ID}
mkdir -p "$RUN_DIR"
ln -sfn "${VR_ASSETS:-/workspace/stochrl_t042/maniskill_assets}" "$WT/third_party/RLinf/rlinf/envs/sim/maniskill/assets"
LOGX=(env.train.vla_residual.log_rollouts=True runner.save_interval=${T049_SAVE:-9})
VS=(env.train.vla_residual.vhat_score=True env.train.vla_residual.vhat_score_mode=max
    env.eval.vla_residual.vhat_score=True env.eval.vla_residual.vhat_score_mode=max)
case $COND in
  vmax) "$HERE/run.sh" grpo "$SEED" "${VS[@]}" "${LOGX[@]}" "$@" ;;
  *) echo "[t049] unknown cond $COND" >&2; exit 2 ;;
esac
RC=$?
PY=${T022_PY:-/workspace/StochRL/.claude/worktrees/repcritic/.venv/bin/python}
cd "$WT" && PYTHONPATH=$WT/third_party/RLinf:$WT CUDA_VISIBLE_DEVICES="" "$PY" -m vla_residual.t045_metrics \
  --run_dir "$RUN_DIR" || echo "[t049] t045_metrics failed (training rc $RC)" >&2
PYTHONPATH=$WT/third_party/RLinf:$WT CUDA_VISIBLE_DEVICES="" "$PY" -m vla_residual.t049_metrics \
  --run_dir "$RUN_DIR" || echo "[t049] t049_metrics failed (training rc $RC)" >&2
exit $RC
