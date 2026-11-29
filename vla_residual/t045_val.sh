#!/usr/bin/env bash
# T045 validation sequence on physical GPU 0 (outside the harness):
#   crn test (this branch) ; dump E2 code 0b2d9ca ; dump this branch train_crn=False ; dump E2 code again (noise floor)
#   cmp E2 vs branch (must be bitwise at decision 0 and noise/eids at every decision) ; cmp E2 vs E2'.
# E2 code copy: git archive 0b2d9ca vla_residual -> $T045_OLD (+ feat_stats npz and validate_t045.py copied in).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
[ "${CUDA_VISIBLE_DEVICES:-none}" = 0 ] || { echo "[t045] REFUSE: CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}'"; exit 3; }
OUTV=${1:-/outputs/StochRL/t045/val}; OLD=${T045_OLD:-/workspace/stochrl_t045/oldcode}; S=/workspace/stochrl_t045/val
mkdir -p "$OUTV" "$S"
PY=${T022_PY:-/workspace/StochRL/.claude/worktrees/repcritic/.venv/bin/python}
RLINF=$WT/third_party/RLinf
ln -sfn "${VR_ASSETS:-/workspace/stochrl_t042/maniskill_assets}" "$RLINF/rlinf/envs/sim/maniskill/assets"
export VK_ICD_FILENAMES=$WT/repcritic/vulkan/nvidia_icd.json VK_DRIVER_FILES=$WT/repcritic/vulkan/nvidia_icd.json
export TOKENIZERS_PARALLELISM=false HF_HOME=${HF_HOME:-/cache/huggingface} RC_POLICY_MB=${RC_POLICY_MB:-8}
new() { (cd "$WT" && PYTHONPATH=$RLINF:$WT "$PY" -m vla_residual.validate_t045 "$@"); }
old() { (cd "$OLD" && PYTHONPATH=$RLINF:$OLD:$WT "$PY" -m vla_residual.validate_t045 "$@"); }
new --test crn --out "$OUTV"
old --test dump --path "$S/e2_a.pt"
new --test dump --path "$S/crn_off.pt"
old --test dump --path "$S/e2_b.pt"
new --test cmp --a "$S/e2_a.pt" --b "$S/crn_off.pt" --out "$OUTV" --name e2_vs_crn_off
new --test cmp --a "$S/e2_a.pt" --b "$S/e2_b.pt" --out "$OUTV" --name e2_vs_e2_floor
