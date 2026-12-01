#!/usr/bin/env bash
# T054 smoke outside the harness, physical GPU ${T054_GPU:-2} (0 or 2 only): one mix_cost GRPO update (covers the mix
# path + the cost term), val + save at update 1, 32 eval episodes. Logs "wall=Ns" (summed into the budget).
# Waits until the GPU is free and no t053-t056 run is queued / running.
# usage: vla_residual/pre_t054.sh
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
D=/outputs/StochRL/t054
G=${T054_GPU:-2}
case $G in 0|2) ;; *) echo "REFUSE GPU $G"; exit 3 ;; esac
export CUDA_VISIBLE_DEVICES=$G
log() { echo "[$(date -Is)] $*"; }
free_g() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$G '$1==g && $2<1000 {f=1} END {print f+0}'; }
busy() { cat /outputs/StochRL/runs/t05[3-6]-*/STATUS 2>/dev/null | grep -cE "^(queued|running)$"; }
until [ "$(free_g)" -eq 1 ] && [ "$(busy)" -eq 0 ]; do sleep 30; done
out=$D/smoke_mix_cost
rm -rf "$out"; T0=$(date +%s)
RUN_ID=t054-smoke-mix_cost RUN_DIR=$out "$HERE/run_t054.sh" mix_cost 0 runner.max_epochs=1 runner.val_check_interval=1 \
  runner.save_interval=1 env.eval.rollout_epoch=1 > "$D/smoke_mix_cost.log" 2>&1
log "smoke mix_cost rc=$? wall=$(( $(date +%s) - T0 ))s"
