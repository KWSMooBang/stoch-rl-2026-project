#!/usr/bin/env bash
# T052 pre-training checks outside the harness (single process, physical GPU ${T052_GPU:-1}; 0 or 1 only).
# usage: vla_residual/val_t052.sh env
set -uo pipefail
MODE=${1:-env}
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
PY=${T022_PY:-/workspace/StochRL/.claude/worktrees/repcritic/.venv/bin/python}
RLINF=$WT/third_party/RLinf
ln -sfn "${VR_ASSETS:-/workspace/stochrl_t016/maniskill_assets}" "$RLINF/rlinf/envs/sim/maniskill/assets"
export PYTHONPATH=$RLINF:$WT${PYTHONPATH:+:$PYTHONPATH}
export VK_ICD_FILENAMES=$WT/repcritic/vulkan/nvidia_icd.json VK_DRIVER_FILES=$WT/repcritic/vulkan/nvidia_icd.json
export TOKENIZERS_PARALLELISM=false HF_HOME=${HF_HOME:-/cache/huggingface} RC_POLICY_MB=${RC_POLICY_MB:-8}
G=${T052_GPU:-1}
case $G in 0|1) ;; *) echo "[val_t052] REFUSE GPU $G"; exit 3 ;; esac
export CUDA_VISIBLE_DEVICES=$G
cd "$WT"
T0=$(date +%s)
"$PY" -m vla_residual.validate_t052 --mode "$MODE"
RC=$?
echo "[val_t052] $MODE rc=$RC wall=$(( $(date +%s) - T0 ))s"
exit $RC
