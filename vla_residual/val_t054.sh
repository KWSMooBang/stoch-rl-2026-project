#!/usr/bin/env bash
# T054 pre-training checks outside the harness (single process, physical GPU ${T054_GPU:-2}; 0 or 2 only).
# usage: vla_residual/val_t054.sh <unit|beta|env>
set -uo pipefail
MODE=${1:-env}
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
PY=${T022_PY:-/workspace/StochRL/.claude/worktrees/repcritic/.venv/bin/python}
RLINF=$WT/third_party/RLinf
ln -sfn "${VR_ASSETS:-/workspace/stochrl_t016/maniskill_assets}" "$RLINF/rlinf/envs/sim/maniskill/assets"
export PYTHONPATH=$RLINF:$WT${PYTHONPATH:+:$PYTHONPATH}
export VK_ICD_FILENAMES=$WT/repcritic/vulkan/nvidia_icd.json VK_DRIVER_FILES=$WT/repcritic/vulkan/nvidia_icd.json
export TOKENIZERS_PARALLELISM=false HF_HOME=${HF_HOME:-/cache/huggingface} RC_POLICY_MB=${RC_POLICY_MB:-8}
export T054_TMP=${T054_TMP:-${CLAUDE_JOB_DIR:-/tmp}/tmp}
G=${T054_GPU:-2}
case $G in 0|2) ;; *) echo "[val_t054] REFUSE GPU $G"; exit 3 ;; esac
export CUDA_VISIBLE_DEVICES=$G VR_GPUS="0 2"
[ "$MODE" = env ] || export CUDA_VISIBLE_DEVICES=""
cd "$WT"
T0=$(date +%s)
"$PY" -m vla_residual.validate_t054 --mode "$MODE"
RC=$?
echo "[val_t054] $MODE rc=$RC wall=$(( $(date +%s) - T0 ))s"
exit $RC
