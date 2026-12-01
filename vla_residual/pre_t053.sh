#!/usr/bin/env bash
# T053 pre-training GPU work outside the harness, physical GPU ${T053_GPU:-2} (0 or 2 only), sequential:
#   val   : validate_t053.py (flag-off bitwise / hand-computed privileged vector)
#   smoke : 1-update GRPO run with obs_oracle (val + save at update 1, 32 eval episodes)
# usage: vla_residual/pre_t053.sh [val] [smoke]   (log lines "wall=Ns" are summed into the budget)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
D=/outputs/StochRL/t053
G=${T053_GPU:-2}
case $G in 0|2) ;; *) echo "REFUSE GPU $G"; exit 3 ;; esac
export CUDA_VISIBLE_DEVICES=$G VR_ALLOWED_GPUS=0,2
PY=${T022_PY:-/workspace/StochRL/.claude/worktrees/repcritic/.venv/bin/python}
log() { echo "[$(date -Is)] $*"; }
# L1 2026-12-01: GPU work outside the harness runs one at a time under flock $LOCK and only with >= 18 GB free on G.
LOCK=/outputs/StochRL/gpu2.lock
free_mib() { nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' -v g=$G '$1==g {print $2}'; }
locked() {  # locked <fn>: wait for >= 18 GB free, take the lock, re-check, run (retry if memory got taken meanwhile)
  while true; do
    until [ "$(free_mib)" -ge 18432 ]; do sleep 30; done
    flock "$LOCK" bash -c '[ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i '"$G"')" -ge 18432 ] || exit 75; exec "$0" __run '"$1" "$0"
    rc=$?; [ $rc -eq 75 ] && { log "lock taken but < 18 GB free on GPU $G; retry"; sleep 30; continue; }
    return $rc
  done
}
RLINF=$WT/third_party/RLinf
ln -sfn "${VR_ASSETS:-/workspace/stochrl_t016/maniskill_assets}" "$RLINF/rlinf/envs/sim/maniskill/assets"
mkdir -p $D
val() {
  local T0; T0=$(date +%s)
  ( export PYTHONPATH=$RLINF:$WT VK_ICD_FILENAMES=$WT/repcritic/vulkan/nvidia_icd.json \
      VK_DRIVER_FILES=$WT/repcritic/vulkan/nvidia_icd.json TOKENIZERS_PARALLELISM=false \
      HF_HOME=${HF_HOME:-/cache/huggingface} RC_POLICY_MB=${RC_POLICY_MB:-8}
    cd "$WT" && "$PY" -m vla_residual.validate_t053 ) > "$D/val_env.log" 2>&1
  log "val rc=$? wall=$(( $(date +%s) - T0 ))s"
}
smoke() {
  local out=$D/smoke_grpo
  rm -rf "$out"; local T0; T0=$(date +%s)
  RUN_ID=t053-smoke-grpo RUN_DIR=$out "$HERE/run_t053.sh" 0 runner.max_epochs=1 runner.val_check_interval=1 \
    runner.save_interval=1 env.eval.rollout_epoch=1 > "$D/smoke_grpo.log" 2>&1
  log "smoke grpo rc=$? wall=$(( $(date +%s) - T0 ))s"
}
if [ "${1:-}" = __run ]; then  # inside the lock
  case $2 in val) val ;; smoke) smoke ;; esac
  exit 0
fi
STEPS=("$@"); [ ${#STEPS[@]} -eq 0 ] && STEPS=(val smoke)
for step in "${STEPS[@]}"; do
  log "$step: waiting for GPU $G (>= 18 GB free) + $LOCK"
  locked "$step"
done
