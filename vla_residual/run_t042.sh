#!/usr/bin/env bash
# T042: E2 GRPO residual (t022-grpo-s0 / t030-grpo-s1,s2 config) with the VLM feature block of the observation
# (VLM17 image-token mean, 2048) replaced by the RL token z_rl (stage-1 RLT encoder on the frozen pi0.5 prefix,
# standardized with train stats, clipped +-5). One flag (vla_residual.rlt_ckpt) set for both env splits; everything
# else (obs dim 2092, MLP, qpos, base chunk, t/16, alpha, reward, lr, env steps, eval seed 1000, held-out 128) is E2.
# usage: vla_residual/run_t042.sh <seed> [extra hydra overrides (smoke only)]
set -uo pipefail
SEED=${1:?seed}; shift 1
HERE=$(cd "$(dirname "$0")" && pwd)
# human instruction (2026-11-28): T042 runs on physical GPU 0 ONLY (GPU 1 and 3 forbidden).
if [ "${CUDA_VISIBLE_DEVICES:-none}" != 0 ]; then
  echo "[t042] REFUSE: CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}' (allowed: 0)"; exit 3
fi
CKPT=${T042_RLT_CKPT:-/workspace/stochrl_t042/stage1/rlt_ckpt.pt}
[ -f "$CKPT" ] || { echo "[t042] missing RLT checkpoint $CKPT" >&2; exit 2; }
export RUN_ID=${RUN_ID:-t042-rlt-s$SEED}
export RUN_DIR=${RUN_DIR:-/workspace/stochrl_t042/scratch/$RUN_ID}
mkdir -p "$RUN_DIR"
stat -c '%n %s %y' "$CKPT" > "$RUN_DIR/t042_rlt_ckpt.txt"
exec "$HERE/run.sh" grpo "$SEED" env.train.vla_residual.rlt_ckpt="$CKPT" env.eval.vla_residual.rlt_ckpt="$CKPT" "$@"
