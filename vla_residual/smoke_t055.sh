#!/usr/bin/env bash
# T055 real-GPU smoke on physical GPU 2 (L1 2026-12-01): under flock /outputs/StochRL/gpu2.lock, wait until GPU 2 has
# >= 18 GB free and no t053-t056 run is queued/running, then a 1-update PPO dist-PBRS run (run_t052.sh ppo, seed 1;
# val + save at update 1, 1 eval rollout epoch) -> /outputs/StochRL/t055/smoke_ppo{,.log}. Checks the {0,2} guard
# end to end (run_t052.sh, run.sh, repcritic/rc_common.py inside the Ray env workers).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
D=/outputs/StochRL/t055; mkdir -p "$D"
exec flock /outputs/StochRL/gpu2.lock bash -c '
  HERE=$1; D=$2
  free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 2; }
  busy() { cat /outputs/StochRL/runs/t05[3-6]-*/STATUS 2>/dev/null | grep -cE "^(queued|running)$"; }
  until [ "$(free_mb)" -ge 18432 ] && [ "$(busy)" -eq 0 ]; do sleep 30; done
  echo "[smoke_t055] start $(date -Is) free=$(free_mb) MiB"
  rm -rf "$D/smoke_ppo"; T0=$(date +%s)
  CUDA_VISIBLE_DEVICES=2 RUN_ID=t055-smoke-ppo RUN_DIR=$D/smoke_ppo "$HERE/run_t052.sh" ppo 1 runner.max_epochs=1 \
    runner.val_check_interval=1 runner.save_interval=1 env.eval.rollout_epoch=1 > "$D/smoke_ppo.log" 2>&1
  echo "[smoke_t055] rc=$? wall=$(( $(date +%s) - T0 ))s"' _ "$HERE" "$D"
