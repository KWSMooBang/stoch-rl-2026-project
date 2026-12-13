#!/usr/bin/env bash
# T074: copy of t073_py.sh for physical GPU ${T074_GPU:-1} (one of 0 1 2 4 5, never 3). Run under t074_chain.sh (holds the locks).
# usage: vla_residual/t074_py.sh <script.py> [args...]
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-${T074_GPU:-1}}
export VR_ALLOWED_GPUS="0 1 2 4 5"
case $CUDA_VISIBLE_DEVICES in 0|1|2|4|5) ;; *) echo "[t074] REFUSE: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >&2; exit 3 ;; esac
PY=${T058_PY:-/workspace/data0/t058/venv/bin/python}
RLINF=$WT/third_party/RLinf
export RT_ROBOTWIN=${RT_ROBOTWIN:-/workspace/data0/t058/RoboTwin}
export PYTHONPATH=$RT_ROBOTWIN:$RLINF:$WT${PYTHONPATH:+:$PYTHONPATH}
export EMBODIED_PATH=$RLINF/examples/embodiment
export VK_ICD_FILENAMES=$WT/repcritic/vulkan/nvidia_icd.json VK_DRIVER_FILES=$WT/repcritic/vulkan/nvidia_icd.json
export TOKENIZERS_PARALLELISM=false HF_HOME=${HF_HOME:-/cache/huggingface} ROBOT_PLATFORM=ALOHA
export RC_POLICY_MB=${RC_POLICY_MB:-8}
cd "$RT_ROBOTWIN"   # RoboTwin resolves some asset paths relative to cwd
exec "$PY" "$@"
