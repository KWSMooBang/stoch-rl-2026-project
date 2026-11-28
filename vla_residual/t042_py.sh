#!/usr/bin/env bash
# T042: run a vla_residual python module outside Ray/harness on physical GPU 0 only (stage 1, validation).
# usage: vla_residual/t042_py.sh <module> [args...]     e.g. vla_residual/t042_py.sh vla_residual.rlt_stage1 --bench
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
if [ "${CUDA_VISIBLE_DEVICES:-none}" != 0 ]; then
  echo "[t042] REFUSE: CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}' (allowed: 0)"; exit 3
fi
RLINF=$WT/third_party/RLinf
PY=${T022_PY:-/workspace/StochRL/.claude/worktrees/repcritic/.venv/bin/python}
# T042: /workspace/stochrl_t016 was deleted (cleanup 2026-11-23); same HF dataset RLinf/maniskill_assets@c23fc18 restored
VR_ASSETS=${VR_ASSETS:-/workspace/stochrl_t042/maniskill_assets}
[ -e "$RLINF/rlinf/envs/sim/maniskill/assets" ] || ln -sfn "$VR_ASSETS" "$RLINF/rlinf/envs/sim/maniskill/assets"
export PYTHONPATH=$RLINF:$WT${PYTHONPATH:+:$PYTHONPATH}
export VK_ICD_FILENAMES=$WT/repcritic/vulkan/nvidia_icd.json VK_DRIVER_FILES=$WT/repcritic/vulkan/nvidia_icd.json
export TOKENIZERS_PARALLELISM=false HF_HOME=${HF_HOME:-/cache/huggingface}
export RC_POLICY_MB=${RC_POLICY_MB:-8}
cd "$WT"
exec "$PY" -m "$@"
