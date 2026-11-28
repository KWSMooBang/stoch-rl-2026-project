#!/usr/bin/env bash
# T045 CRN-GRPO: E2 (GRPO, VLA-feature residual input; same config as t022-grpo-s0 / t030-grpo-s1,s2) with ONE change:
# the 8 envs of a GRPO group share the pi0.5 flow noise xi (vla_residual.train_crn=True, train split only; the eval
# split keeps its (episode id, decision, rep) seeding). Logging-only extras (no effect on training):
#   env.train.vla_residual.log_rollouts=True  -> $RUN_DIR/rollouts/rNNNN.npz (obs, u, outcome per rollout epoch)
#   runner.save_interval=${T045_SAVE:-9}       -> actor weights every 9 updates (RLinf requires save_interval % val_check_interval
#                                                == 0; E2 val_check_interval = 9). Offline gradient statistics use the latest saved weights.
# After training: vla_residual.t045_gradstats run -> $RUN_DIR/t045_gradstats.json, merged into metrics.json["t045"].
# usage: vla_residual/run_t045.sh <crn|e2> <seed> [extra hydra overrides (smoke only)]
set -uo pipefail
COND=${1:?cond}; SEED=${2:?seed}; shift 2
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
# human instruction (2026-11-28): T045 runs on physical GPU 0 ONLY (GPU 1 and 3 forbidden).
if [ "${CUDA_VISIBLE_DEVICES:-none}" != 0 ]; then
  echo "[t045] REFUSE: CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}' (allowed: 0)"; exit 3
fi
export RUN_ID=${RUN_ID:-t045-$COND-s$SEED}
export RUN_DIR=${RUN_DIR:-/workspace/stochrl_t045/scratch/$RUN_ID}
mkdir -p "$RUN_DIR"
ln -sfn "${VR_ASSETS:-/workspace/stochrl_t042/maniskill_assets}" "$WT/third_party/RLinf/rlinf/envs/sim/maniskill/assets"
LOGX=(env.train.vla_residual.log_rollouts=True runner.save_interval=${T045_SAVE:-9})
case $COND in
  crn) "$HERE/run.sh" grpo "$SEED" env.train.vla_residual.train_crn=True "${LOGX[@]}" "$@" ;;
  e2)  "$HERE/run.sh" grpo "$SEED" "${LOGX[@]}" "$@" ;;
  *) echo "[t045] unknown cond $COND" >&2; exit 2 ;;
esac
RC=$?
PY=${T022_PY:-/workspace/StochRL/.claude/worktrees/repcritic/.venv/bin/python}
cd "$WT" && PYTHONPATH=$WT/third_party/RLinf:$WT CUDA_VISIBLE_DEVICES="" "$PY" -m vla_residual.t045_metrics \
  --run_dir "$RUN_DIR" || echo "[t045] t045_metrics failed (training rc $RC)" >&2
exit $RC
