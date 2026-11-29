#!/usr/bin/env bash
# T049 pre-training GPU work outside the harness (physical GPU T049_GPU, default 1; 0 or 1 only): waits for it
# < 1000 MiB, then env check and smoke (3 updates, val/save every 2). Log: /outputs/StochRL/t049/pre.log
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
D=/outputs/StochRL/t049
log() { echo "[$(date -Is)] $*"; }
G=${T049_GPU:-1}
case $G in 0|1) ;; *) log "REFUSE GPU $G"; exit 3 ;; esac
free_1() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$G '$1==g && $2<1000 {f=1} END {print f+0}'; }
log "waiting for GPU $G"
until [ "$(free_1)" -eq 1 ]; do sleep 60; done
log "GPU $G free"
T0=$(date +%s); T049_GPU=$G "$HERE/val_t049.sh" env > "$D/val_env.log" 2>&1; rc=$?
log "val env rc=$rc wall=$(( $(date +%s) - T0 ))s"
until [ "$(free_1)" -eq 1 ]; do sleep 30; done
T0=$(date +%s)
rm -rf "$D/smoke"
CUDA_VISIBLE_DEVICES=$G RUN_ID=t049-smoke RUN_DIR=$D/smoke "$HERE/run_t049.sh" vmax 0 \
  runner.save_interval=2 runner.max_epochs=3 runner.val_check_interval=2 env.eval.rollout_epoch=1 > "$D/smoke.log" 2>&1
log "smoke rc=$? wall=$(( $(date +%s) - T0 ))s"
