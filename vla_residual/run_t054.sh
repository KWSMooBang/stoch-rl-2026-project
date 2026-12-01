#!/usr/bin/env bash
# T054 GRPO mix-hold: E2 (t022_grpo = t022-grpo-s0 config: 27 updates, 2 x 32 envs x 16 decisions = 1024 decision
# slots / update, group 8) with two changes, both train split only (vla_residual/core.py, T054 docstring):
#   1. success never terminates a train episode (every episode runs 16 decisions, truncation at the 16th; T029)
#   2. GRPO score  mix      : R = 0.5 1[once] + 0.5 1[end] + 0.5 (1/16) sum_t 1[success_t]
#                  mix_cost : R = mix - beta (1/16) sum_t ||tanh u_t||^2   (beta = T054_BETA, pre-registered 0.1573)
# Logging only: env.eval.vla_residual.res_log=True (held-out residual pre/post success per episode).
# After training: t054_metrics -> metrics.json["t054"].
# usage: vla_residual/run_t054.sh <mix|mix_cost> <seed> [extra hydra overrides (smoke only)]
set -uo pipefail
MODE=${1:?mix|mix_cost}; SEED=${2:?seed}; shift 2
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
# GPU: physical 0 or 2 only (L1 correction 2026-12-01: GPU 1 = lab_UNITAS-RL, GPU >= 3 forbidden), before any CUDA.
case "${CUDA_VISIBLE_DEVICES:-none}" in
  0|2) ;;
  *) echo "[t054] REFUSE: CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}' (allowed: 0 or 2)"; exit 3 ;;
esac
export VR_GPUS="0 2"
export RUN_ID=${RUN_ID:-t054-$MODE-s$SEED}
export RUN_DIR=${RUN_DIR:-/workspace/stochrl_t054/scratch/$RUN_ID}
mkdir -p "$RUN_DIR"
ln -sfn "${VR_ASSETS:-/workspace/stochrl_t016/maniskill_assets}" "$WT/third_party/RLinf/rlinf/envs/sim/maniskill/assets"
case $MODE in
  mix)      SC=(env.train.vla_residual.score_mode=mix) ;;
  mix_cost) SC=(env.train.vla_residual.score_mode=mix_cost env.train.vla_residual.mix_beta=${T054_BETA:-0.1573}) ;;
  *) echo "[t054] unknown mode $MODE" >&2; exit 2 ;;
esac
"$HERE/run.sh" grpo "$SEED" "${SC[@]}" env.eval.vla_residual.res_log=True "$@"
RC=$?
PY=${T022_PY:-/workspace/StochRL/.claude/worktrees/repcritic/.venv/bin/python}
cd "$WT"
PYTHONPATH=$WT/third_party/RLinf:$WT CUDA_VISIBLE_DEVICES="" "$PY" -m vla_residual.t054_metrics \
  --run_dir "$RUN_DIR" || echo "[t054] t054_metrics failed (training rc $RC)" >&2
exit $RC
