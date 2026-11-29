#!/usr/bin/env bash
# T045: run a vla_residual python module outside Ray/harness on physical GPU 0 only (validation).
# usage: vla_residual/t045_py.sh <module> [args...]     e.g. vla_residual/t045_py.sh vla_residual.validate_t045 --test restore
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
if [ "${CUDA_VISIBLE_DEVICES:-none}" != 0 ]; then
  echo "[t045] REFUSE: CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}' (allowed: 0)"; exit 3
fi
RLINF=$WT/third_party/RLinf
PY=${T022_PY:-/workspace/StochRL/.claude/worktrees/repcritic/.venv/bin/python}
VR_ASSETS=${VR_ASSETS:-/workspace/stochrl_t042/maniskill_assets}
ln -sfn "$VR_ASSETS" "$RLINF/rlinf/envs/sim/maniskill/assets"
export PYTHONPATH=$RLINF:$WT${PYTHONPATH:+:$PYTHONPATH}
export VK_ICD_FILENAMES=$WT/repcritic/vulkan/nvidia_icd.json VK_DRIVER_FILES=$WT/repcritic/vulkan/nvidia_icd.json
export TOKENIZERS_PARALLELISM=false HF_HOME=${HF_HOME:-/cache/huggingface}
export RC_POLICY_MB=${RC_POLICY_MB:-8}
cd "$WT"
exec "$PY" -m "$@"
