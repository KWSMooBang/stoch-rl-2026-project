#!/usr/bin/env bash
# T056: run a vla_residual python module outside Ray/harness on physical GPU 0 or 2 only (validation / sweep).
# usage: CUDA_VISIBLE_DEVICES=2 vla_residual/t056_py.sh <module> [args...]
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
case "${CUDA_VISIBLE_DEVICES:-none}" in
  0|2) ;;
  *) echo "[t056] REFUSE: CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}' (allowed: 0 2)"; exit 3 ;;
esac
RLINF=$WT/third_party/RLinf
PY=${T022_PY:-/workspace/StochRL/.claude/worktrees/repcritic/.venv/bin/python}
ln -sfn "${VR_ASSETS:-/workspace/stochrl_t016/maniskill_assets}" "$RLINF/rlinf/envs/sim/maniskill/assets"
export PYTHONPATH=$RLINF:$WT${PYTHONPATH:+:$PYTHONPATH}
export VK_ICD_FILENAMES=$WT/repcritic/vulkan/nvidia_icd.json VK_DRIVER_FILES=$WT/repcritic/vulkan/nvidia_icd.json
export TOKENIZERS_PARALLELISM=false HF_HOME=${HF_HOME:-/cache/huggingface}
export RC_POLICY_MB=${RC_POLICY_MB:-8} VR_ALLOWED_GPUS="0 2"
cd "$WT"
exec "$PY" -m "$@"
