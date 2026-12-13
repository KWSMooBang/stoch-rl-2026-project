#!/usr/bin/env bash
# T074: ManiSkill (repcritic venv) python outside Ray/harness on physical GPU in {0 1 2 4 5} (never 3); run under
# t074_gpu.sh (holds the locks). = t045_py.sh with the T074 GPU set and a script path instead of a module.
# usage: vla_residual/t074_ms_py.sh <script.py> [args...]
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
case ${CUDA_VISIBLE_DEVICES:-none} in 0|1|2|4|5) ;; *) echo "[t074] REFUSE: CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}'" >&2; exit 3 ;; esac
export VR_ALLOWED_GPUS="0 1 2 4 5"
RLINF=$WT/third_party/RLinf
PY=${T022_PY:-/workspace/StochRL/.claude/worktrees/repcritic/.venv/bin/python}
VR_ASSETS=${VR_ASSETS:-/workspace/stochrl_t042/maniskill_assets}
[ -e "$RLINF/rlinf/envs/sim/maniskill/assets" ] || ln -sfn "$VR_ASSETS" "$RLINF/rlinf/envs/sim/maniskill/assets"
export PYTHONPATH=$RLINF:$WT${PYTHONPATH:+:$PYTHONPATH}
export EMBODIED_PATH=$RLINF/examples/embodiment
export VK_ICD_FILENAMES=$WT/repcritic/vulkan/nvidia_icd.json VK_DRIVER_FILES=$WT/repcritic/vulkan/nvidia_icd.json
export TOKENIZERS_PARALLELISM=false HF_HOME=${HF_HOME:-/cache/huggingface}
export RC_POLICY_MB=${RC_POLICY_MB:-8}
cd "$WT"
exec "$PY" "$@"
