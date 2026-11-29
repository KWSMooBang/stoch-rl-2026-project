#!/usr/bin/env bash
# T047: run a python module of this worktree on physical GPU 1 ONLY (human instruction 2026-11-29: GPU 0/3 forbidden).
# usage: CUDA_VISIBLE_DEVICES=1 vla_residual/t047_py.sh vla_residual.ood_eval --env ... [args]
set -uo pipefail
if [ "${CUDA_VISIBLE_DEVICES:-none}" != 1 ]; then
  echo "[t047] REFUSE: CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}' (allowed: 1)" >&2; exit 3
fi
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE"); RLINF=$WT/third_party/RLinf
PY=${T022_PY:-/workspace/StochRL/.claude/worktrees/repcritic/.venv/bin/python}
ln -sfn "${VR_ASSETS:-/workspace/stochrl_t042/maniskill_assets}" "$RLINF/rlinf/envs/sim/maniskill/assets"
export PYTHONPATH=$RLINF:$WT${PYTHONPATH:+:$PYTHONPATH}
export VK_ICD_FILENAMES=$WT/repcritic/vulkan/nvidia_icd.json VK_DRIVER_FILES=$WT/repcritic/vulkan/nvidia_icd.json
export TOKENIZERS_PARALLELISM=false HF_HOME=${HF_HOME:-/cache/huggingface}
export RC_POLICY_MB=${RC_POLICY_MB:-8}
cd "$WT"
exec "$PY" -m "$@"
