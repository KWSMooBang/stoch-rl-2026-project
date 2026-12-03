#!/usr/bin/env bash
# T058: run a python entry with the RoboTwin venv on physical GPU 0 only (outside the harness).
# usage: vla_residual/t058_py.sh <script.py> [args...]
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export VR_ALLOWED_GPUS=${VR_ALLOWED_GPUS:-0}
[ "$CUDA_VISIBLE_DEVICES" = "0" ] || { echo "[t058] REFUSE: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES (GPU 0 only)" >&2; exit 3; }
[ -e /outputs/StochRL/t058/GPU0_RESERVED ] || { echo "[t058] /outputs/StochRL/t058/GPU0_RESERVED missing" >&2; exit 3; }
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
