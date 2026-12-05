#!/usr/bin/env bash
# T063: run a python entry with the RoboTwin venv and the frozen pi0 base (RT_POLICY=pi0), outside the harness.
# GPU guard (L1 amendment 2026-12-05): physical GPU 0, 4 or 5 only; exit 3 before CUDA otherwise.
# usage: CUDA_VISIBLE_DEVICES=<0|4|5> vla_residual/t063_py.sh <script.py> [args...]
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
case "${CUDA_VISIBLE_DEVICES:-none}" in 0|4|5) ;; *) echo "[t063] REFUSE: CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}' (0/4/5 only)" >&2; exit 3 ;; esac
export VR_ALLOWED_GPUS="0 4 5"
export RT_POLICY=${RT_POLICY:-pi0}
PY=${T058_PY:-/workspace/data0/t058/venv/bin/python}
RLINF=$WT/third_party/RLinf
export RT_ROBOTWIN=${RT_ROBOTWIN:-/workspace/data0/t058/RoboTwin}
export PYTHONPATH=$RT_ROBOTWIN:$RLINF:$WT${PYTHONPATH:+:$PYTHONPATH}
export EMBODIED_PATH=$RLINF/examples/embodiment
export VK_ICD_FILENAMES=$WT/repcritic/vulkan/nvidia_icd.json VK_DRIVER_FILES=$WT/repcritic/vulkan/nvidia_icd.json
export TOKENIZERS_PARALLELISM=false HF_HOME=${HF_HOME:-/cache/huggingface} ROBOT_PLATFORM=ALOHA
export RC_POLICY_MB=${RC_POLICY_MB:-4}
export RT_CLEAR_CACHE_FREQ=${RT_CLEAR_CACHE_FREQ:-8}
cd "$RT_ROBOTWIN"   # RoboTwin resolves some asset paths relative to cwd
exec "$PY" "$@"
