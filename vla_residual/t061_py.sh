#!/usr/bin/env bash
# T061: run a python entry with the RoboTwin venv + OpenVLA-OFT base on physical GPU 0 only, outside the harness.
# usage: RT_TASK=<place_container_plate|handover_block> vla_residual/t061_py.sh <script.py> [args...]
# GPU 0 sharing rule (human 2026-12-04, T060/T061): hold `flock /outputs/StochRL/gpu0.lock` for the whole job and
# start only when GPU 0 has >= 20 GB free and no StochRL t06x run is queued/running (waits otherwise).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export VR_ALLOWED_GPUS=0
[ "$CUDA_VISIBLE_DEVICES" = "0" ] || { echo "[t061] REFUSE: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES (GPU 0 only)" >&2; exit 3; }
[ -e /outputs/StochRL/t058/GPU0_RESERVED ] || { echo "[t061] /outputs/StochRL/t058/GPU0_RESERVED missing" >&2; exit 3; }
if [ -z "${T061_LOCKED:-}" ]; then
  free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0; }
  n_active() { local n=0 s; for s in /outputs/StochRL/runs/t06*/STATUS; do [ -f "$s" ] && grep -qE '^(queued|running)$' "$s" && n=$((n+1)); done; echo $n; }
  exec 9>/outputs/StochRL/gpu0.lock
  while true; do
    echo "[t061] waiting for gpu0.lock ($(date -Is))" >&2
    flock 9   # blocking: queue for the lock
    [ "$(free_mb)" -ge 20480 ] && [ "$(n_active)" -eq 0 ] && break
    echo "[t061] lock held but GPU0 free $(free_mb) MiB / active t06x runs $(n_active): release and wait" >&2
    flock -u 9; sleep 60
  done
  echo "[t061] gpu0.lock held, GPU0 free $(free_mb) MiB ($(date -Is))" >&2
fi
PY=${T058_PY:-/workspace/data0/t058/venv/bin/python}
RLINF=$WT/third_party/RLinf
export RT_POLICY=oft RT_TASK=${RT_TASK:?RT_TASK}
export RT_ROBOTWIN=${RT_ROBOTWIN:-/workspace/data0/t058/RoboTwin}
export RT_OFT_PYLIB=${RT_OFT_PYLIB:-/workspace/data0/t061/pylib}
export PYTHONPATH=$RT_ROBOTWIN:$RLINF:$WT:$RT_OFT_PYLIB${PYTHONPATH:+:$PYTHONPATH}
export EMBODIED_PATH=$RLINF/examples/embodiment
export VK_ICD_FILENAMES=$WT/repcritic/vulkan/nvidia_icd.json VK_DRIVER_FILES=$WT/repcritic/vulkan/nvidia_icd.json
export TOKENIZERS_PARALLELISM=false HF_HOME=${HF_HOME:-/cache/huggingface} ROBOT_PLATFORM=ALOHA
export RC_POLICY_MB=${RC_POLICY_MB:-4} RT_CLEAR_CACHE_FREQ=${RT_CLEAR_CACHE_FREQ:-8}
cd "$RT_ROBOTWIN"   # RoboTwin resolves some asset paths relative to cwd
# the lock fd 9 stays open in the python process -> lock held until it exits
exec "$PY" "$@"
