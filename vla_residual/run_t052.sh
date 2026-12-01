#!/usr/bin/env bash
# T052 distance progress (privileged sim geometry; actor obs unchanged = E2 / T022):
#   grpo : E2 (t022_grpo, = t022-grpo-s0 / T049 config) with ONE change, the GRPO score
#          R = 1 on success, 0.5 p(s_T) on failure   (env.train.vla_residual.score_mode=dist_final)
#   ppo  : T022 PPO (t022_ppo) with the T024 PBRS path, Phi = p (+env.train.vla_residual.pbrs.potential=dist),
#          beta 1.0, gamma 0.96 (= algorithm.gamma, T024), Phi_T = 1 on success termination, truncation keeps Phi(s').
#   p(s) = [(1 - tanh 10 d_tcp) + g + g (1 - tanh 10 d_xy)] / 3 (vla_residual/core.py dist_progress).
# Logging-only extras (no effect on training): env.eval.vla_residual.dist_log=True (held-out p per episode);
#   grpo also log_rollouts + save_interval 9 as T049 (t045_metrics). After training: t052_metrics -> metrics.json["t052"].
# usage: vla_residual/run_t052.sh <grpo|ppo> <seed> [extra hydra overrides (smoke only)]
set -uo pipefail
ALGO=${1:?algo}; SEED=${2:?seed}; shift 2
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
# GPU: physical 0 or 2 only (T055 spec 2026-12-01 + L1 amendment: GPU 1 = lab_UNITAS-RL, GPU 3+ forbidden;
#   T052 itself ran under {0,1}). Checked before any CUDA init; run.sh enforces the same list via VR_ALLOWED_GPUS.
export VR_ALLOWED_GPUS="0 2"
case " $VR_ALLOWED_GPUS " in
  *" ${CUDA_VISIBLE_DEVICES:-none} "*) ;;
  *) echo "[t052] REFUSE: CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}' (allowed: $VR_ALLOWED_GPUS)"; exit 3 ;;
esac
export RUN_ID=${RUN_ID:-t052-dist-$ALGO-s$SEED}
export RUN_DIR=${RUN_DIR:-/workspace/stochrl_t052/scratch/$RUN_ID}
mkdir -p "$RUN_DIR"
ln -sfn "${VR_ASSETS:-/workspace/stochrl_t016/maniskill_assets}" "$WT/third_party/RLinf/rlinf/envs/sim/maniskill/assets"
EV=(env.eval.vla_residual.dist_log=True)
case $ALGO in
  grpo) "$HERE/run.sh" grpo "$SEED" env.train.vla_residual.score_mode=dist_final "${EV[@]}" \
          env.train.vla_residual.log_rollouts=True runner.save_interval=${T052_SAVE:-9} "$@" ;;
  ppo)  "$HERE/run.sh" ppo "$SEED" \
          +env.train.vla_residual.pbrs.potential=dist +env.train.vla_residual.pbrs.beta=${T052_BETA:-1.0} \
          +env.train.vla_residual.pbrs.gamma=0.96 +env.train.vla_residual.pbrs.phi_term=1.0 "${EV[@]}" "$@" ;;
  *) echo "[t052] unknown algo $ALGO" >&2; exit 2 ;;
esac
RC=$?
PY=${T022_PY:-/workspace/StochRL/.claude/worktrees/repcritic/.venv/bin/python}
cd "$WT"
if [ "$ALGO" = grpo ]; then
  PYTHONPATH=$WT/third_party/RLinf:$WT CUDA_VISIBLE_DEVICES="" "$PY" -m vla_residual.t045_metrics \
    --run_dir "$RUN_DIR" || echo "[t052] t045_metrics failed (training rc $RC)" >&2
fi
PYTHONPATH=$WT/third_party/RLinf:$WT CUDA_VISIBLE_DEVICES="" "$PY" -m vla_residual.t052_metrics \
  --run_dir "$RUN_DIR" || echo "[t052] t052_metrics failed (training rc $RC)" >&2
exit $RC
