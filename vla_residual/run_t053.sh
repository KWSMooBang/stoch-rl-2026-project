#!/usr/bin/env bash
# T053 privileged-state input diagnostic: E2 (t022_grpo = t022-grpo-s0 config) with ONE change, the actor input:
#   "states" = E2's 2092 columns + 8 privileged columns (env.{train,eval}.vla_residual.obs_oracle=True,
#   vla_residual/core.py oracle_vec): 10 (tcp - carrot) | 10 (carrot - plate) | grasp now | 10 (carrot_z - plate_z),
#   at the decision-boundary state; actor.model.obs_dim 2100 (first linear only; default orthogonal init over all
#   columns, zero-initialised last layer kept -> start = B0).
# Diagnostics (no effect on training): +actor.model.vr_wnorm_blocks -> $RUN_DIR/wnorm.jsonl first-layer weight norm per
#   input block (VLA 2048 / qpos 8 / base chunk 35 / t 1 / oracle 8); save_interval 9 (ckpt norms); log_rollouts and
#   eval dist_log as T052. After training: t045_metrics, t053_metrics -> metrics.json["t053"].
# GPU: physical 0 or 2 only (L1 correction 2026-12-01; GPU 1 = lab_UNITAS-RL, GPU >= 3 forbidden). Refuse = exit 3.
# usage: vla_residual/run_t053.sh <seed> [extra hydra overrides (smoke only)]
set -uo pipefail
SEED=${1:?seed}; shift 1
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
case "${CUDA_VISIBLE_DEVICES:-none}" in
  0|2) ;;
  *) echo "[t053] REFUSE: CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}' (allowed: 0 or 2)"; exit 3 ;;
esac
export VR_ALLOWED_GPUS=0,2
export RUN_ID=${RUN_ID:-t053-oracle-grpo-s$SEED}
export RUN_DIR=${RUN_DIR:-/workspace/stochrl_t053/scratch/$RUN_ID}
mkdir -p "$RUN_DIR"
ln -sfn "${VR_ASSETS:-/workspace/stochrl_t016/maniskill_assets}" "$WT/third_party/RLinf/rlinf/envs/sim/maniskill/assets"
"$HERE/run.sh" grpo "$SEED" \
  env.train.vla_residual.obs_oracle=True env.eval.vla_residual.obs_oracle=True actor.model.obs_dim=2100 \
  '+actor.model.vr_wnorm_blocks=[2048,8,35,1,8]' \
  env.eval.vla_residual.dist_log=True env.train.vla_residual.log_rollouts=True \
  runner.save_interval=${T053_SAVE:-9} "$@"
RC=$?
PY=${T022_PY:-/workspace/StochRL/.claude/worktrees/repcritic/.venv/bin/python}
cd "$WT"
PYTHONPATH=$WT/third_party/RLinf:$WT CUDA_VISIBLE_DEVICES="" "$PY" -m vla_residual.t045_metrics \
  --run_dir "$RUN_DIR" || echo "[t053] t045_metrics failed (training rc $RC)" >&2
PYTHONPATH=$WT/third_party/RLinf:$WT CUDA_VISIBLE_DEVICES="" "$PY" -m vla_residual.t053_metrics \
  --run_dir "$RUN_DIR" || echo "[t053] t053_metrics failed (training rc $RC)" >&2
exit $RC
