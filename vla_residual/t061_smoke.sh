#!/usr/bin/env bash
# T061 stage-1 RLinf smoke (off-harness, GPU 0, called from t061_gpu_batch.sh under gpu0.lock):
# real-size training (4 envs x 16 epochs = 64 episodes, GRPO groups of 8) for N updates, then a short eval
# (EVAL_EPOCHS x 4 held-out episodes) at the end; checkpoint at the end. Scratch dirs under /workspace/data0/t061/scratch.
# usage: vla_residual/t061_smoke.sh <task> [n_updates=1] [eval_epochs=2] [extra hydra overrides...]
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
TASK=${1:?task}; N=${2:-1}; EE=${3:-2}; shift; [ $# -gt 0 ] && shift; [ $# -gt 0 ] && shift
export CUDA_VISIBLE_DEVICES=0
export RUN_ID=t061smoke-$TASK-n$N-$(date +%H%M%S)
export RUN_DIR=/workspace/data0/t061/scratch/$RUN_ID
export T061_CKPT_ROOT=/workspace/data0/t061/smoke_ckpt T061_TOTAL=$N T061_SEG=0 VR_SKIP_METRICS=1
echo "[t061 smoke] $RUN_ID -> $RUN_DIR"
"$HERE/run_t061.sh" "$TASK" grpo 0 "env.eval.rollout_epoch=$EE" "$@"
rc=$?
echo "[t061 smoke] rc=$rc run_dir=$RUN_DIR"
exit $rc
