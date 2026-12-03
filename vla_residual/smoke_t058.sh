#!/usr/bin/env bash
# T058 smoke: one RLinf update (8 train envs = 1 GRPO group of 8 / 8 PPO episodes) + 8 held-out eval episodes,
# physical GPU 0 outside the harness. usage: vla_residual/smoke_t058.sh <grpo|ppo>
set -uo pipefail
ALGO=${1:?algo}
HERE=$(cd "$(dirname "$0")" && pwd)
[ -e /outputs/StochRL/t058/GPU0_RESERVED ] || { echo "GPU0_RESERVED missing" >&2; exit 3; }
export CUDA_VISIBLE_DEVICES=0
export RUN_ID=t058-smoke-$ALGO RUN_DIR=/workspace/data0/t058/scratch/t058-smoke-$ALGO
rm -rf "$RUN_DIR"
GS=1; [ "$ALGO" = grpo ] && GS=8
exec "$HERE/run_t058.sh" "$ALGO" 0 \
  env.train.total_num_envs=8 env.eval.total_num_envs=8 env.train.rollout_epoch=1 env.eval.rollout_epoch=1 \
  env.eval.vla_residual.n_eval=8 env.train.group_size=$GS algorithm.group_size=$GS \
  runner.max_epochs=1 runner.val_check_interval=1 runner.save_interval=1 \
  actor.global_batch_size=32 actor.micro_batch_size=32
