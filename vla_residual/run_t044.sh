#!/usr/bin/env bash
# T044: E2 GRPO residual (t022-grpo-s0 / t030-grpo-s1,s2 config, run.sh grpo <seed>) + reset-bank curriculum on the
# TRAIN env only: per GRPO group (8 envs) start category C0 (ordinary reset) 50 %, C1..C4 (T017 train-split snapshots:
# pre-grasp / grasped-lift / carry / pre-place) 12.5 % each; the whole group restores the same snapshot; dec = d.
# Everything else (obs, MLP, alpha, reward, lr, epochs/rollout slots, eval seed 1000 + held-out 128) is E2.
# usage: vla_residual/run_t044.sh <seed> [extra hydra overrides (smoke only)]
set -uo pipefail
SEED=${1:?seed}; shift 1
HERE=$(cd "$(dirname "$0")" && pwd)
# human instruction (2026-11-28): T044 runs on physical GPU 0 ONLY (GPU 1 and 3 forbidden).
if [ "${CUDA_VISIBLE_DEVICES:-none}" != 0 ]; then
  echo "[t044] REFUSE: CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}' (allowed: 0)"; exit 3
fi
BANK=${T044_BANK:-$HERE/t044_bank.json}
P_C0=${T044_P_C0:-0.5}
[ -f "$BANK" ] || { echo "[t044] missing bank $BANK" >&2; exit 2; }
[ -d /workspace/stochrl_t017/snapshots ] || { echo "[t044] missing T017 snapshots" >&2; exit 2; }
export RUN_ID=${RUN_ID:-t044-bank-s$SEED}
export RUN_DIR=${RUN_DIR:-/workspace/stochrl_t044/scratch/$RUN_ID}
mkdir -p "$RUN_DIR"
sha256sum "$BANK" > "$RUN_DIR/t044_bank.sha256"
exec "$HERE/run.sh" grpo "$SEED" \
  "env.train.vla_residual.reset_bank={path:'$BANK',p_c0:$P_C0,w:{C1:1.0,C2:1.0,C3:1.0,C4:1.0}}" "$@"
