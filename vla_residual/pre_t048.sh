#!/usr/bin/env bash
# T048 pre-training GPU work outside the harness (physical GPU T048_GPU, default 0): waits for it < 1000 MiB, then
# env check, held-out V_hat check, smoke (3 updates, val/save every 2). Log: /outputs/StochRL/t048/pre.log
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
D=/outputs/StochRL/t048
log() { echo "[$(date -Is)] $*"; }
G=${T048_GPU:-0}
free_1() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$G '$1==g && $2<1000 {f=1} END {print f+0}'; }
log "waiting for GPU $G"
until [ "$(free_1)" -eq 1 ]; do sleep 60; done
log "GPU $G free"
for m in env heldout; do
  T0=$(date +%s); "$HERE/val_t048.sh" $m > "$D/val_$m.log" 2>&1; rc=$?
  log "val $m rc=$rc wall=$(( $(date +%s) - T0 ))s"
  until [ "$(free_1)" -eq 1 ]; do sleep 30; done
done
T0=$(date +%s)
rm -rf "$D/smoke"
CUDA_VISIBLE_DEVICES=$G RUN_ID=t048-smoke RUN_DIR=$D/smoke "$HERE/run_t048.sh" vscore 0 \
  runner.save_interval=2 runner.max_epochs=3 runner.val_check_interval=2 env.eval.rollout_epoch=1 > "$D/smoke.log" 2>&1
log "smoke rc=$? wall=$(( $(date +%s) - T0 ))s"
