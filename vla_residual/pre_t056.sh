#!/usr/bin/env bash
# T056 pre-submission GPU checks outside the harness (L1 rule 2026-12-01: GPU 2, one at a time via
# flock /outputs/StochRL/gpu2.lock, start only with >= 18 GB free on GPU 2).
#   sweepmini : t056_stage1 on the first 8 states, R0S15 + R8S15 (R0S15 must equal T046 S15 on those 64 episodes)
#   smoke     : run_t056.sh ou 0 0.8 -2.0 with 3 updates, val/save every 2, 1 eval epoch (RLinf end to end)
# usage: nohup setsid vla_residual/pre_t056.sh sweepmini smoke >> /outputs/StochRL/t056/pre.log 2>&1 &
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
D=/outputs/StochRL/t056
mkdir -p "$D"
log() { echo "[$(date -Is)] $*"; }
free2() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 2; }
for step in "$@"; do
  exec 9>/outputs/StochRL/gpu2.lock
  log "$step: waiting for gpu2.lock"
  flock 9
  until [ "$(free2)" -ge 18000 ]; do
    flock -u 9; log "$step: GPU 2 free $(free2) MiB < 18000, wait"; sleep 120
    flock 9
  done
  log "$step: lock held, GPU 2 free $(free2) MiB"
  T0=$(date +%s)
  case $step in
    sweepmini)
      rm -rf "$D/pre_sweepmini"
      CUDA_VISIBLE_DEVICES=2 RUN_DIR=/workspace/stochrl_t056/scratch/sweepmini "$WT/vla_residual/t056_py.sh" \
        vla_residual.t056_stage1 --out "$D/pre_sweepmini" --n_states 8 --conds R0S15,R8S15 > "$D/pre_sweepmini.log" 2>&1
      RC=$? ;;
    smoke)
      rm -rf "$D/smoke"
      CUDA_VISIBLE_DEVICES=2 RUN_ID=t056-smoke RUN_DIR="$D/smoke" VR_TMP_SUFFIX=_pre "$WT/vla_residual/run_t056.sh" \
        ou 0 0.8 -2.0 runner.save_interval=2 runner.max_epochs=3 runner.val_check_interval=2 \
        env.eval.rollout_epoch=1 > "$D/smoke.log" 2>&1
      RC=$? ;;
    *) log "unknown step $step"; RC=2 ;;
  esac
  log "$step rc=$RC wall=$(( $(date +%s) - T0 ))s"
  flock -u 9
done
