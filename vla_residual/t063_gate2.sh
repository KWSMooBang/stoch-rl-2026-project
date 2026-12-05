#!/usr/bin/env bash
# T063 gate part 2 (RLinf path, run_t063.sh), frozen pi0 base, run under t063_offharness.sh:
#   1. base held-out 128 = untrained residual (mean 0, deterministic eval) through final_eval.py, 4 envs x 32,
#      pi0 micro-batch 4, DR rand, eval noise rep 0 = exactly the in-training eval of the run
#   2. 1-update GRPO smoke (full-size train rollout 4 envs x 16 epochs, eval 4 x 2 = 8 held-out, checkpoint 1)
# usage: vla_residual/t063_offharness.sh gate2 vla_residual/t063_gate2.sh [base|smoke|all]
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WHAT=${1:-all}
S=/workspace/data0/t063/scratch
if [ "$WHAT" = base ] || [ "$WHAT" = all ]; then
  RUN_ID=t063-base RUN_DIR=/outputs/StochRL/t063/base_rlinf VR_ENTRY=$HERE/final_eval.py T059_NO_RESUME=1 \
    T059_CKPT_ROOT=$S/ckpt VR_SKIP_METRICS=1 "$HERE/run_t063.sh" grpo 0 || exit 21
fi
if [ "$WHAT" = smoke ] || [ "$WHAT" = all ]; then
  rm -rf "$S/ckpt/t063-smoke1"
  RUN_ID=t063-smoke1 RUN_DIR=/outputs/StochRL/t063/smoke1 T059_CKPT_ROOT=$S/ckpt \
    T059_TOTAL=1 T059_SEG=0 "$HERE/run_t063.sh" grpo 0 env.eval.rollout_epoch=2 runner.val_check_interval=1 \
    runner.save_interval=1 || exit 22
fi
echo "[t063] gate2 done"
