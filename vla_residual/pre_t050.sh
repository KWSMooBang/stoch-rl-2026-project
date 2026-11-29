#!/usr/bin/env bash
# T050 pre-checks run directly on GPU 1 (outside the harness): B0 256 episodes, then 1-update smokes (grpo, ppo; seed 0)
# with in-training eval + checkpoint at update 1 and final eval rep 0 of that checkpoint.
# usage: nohup setsid vla_residual/pre_t050.sh > /outputs/StochRL/t050/pre.log 2>&1 &
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${T050_PRE_GPU:-1}
S=/outputs/StochRL/t050/smoke; mkdir -p "$S"
date -Is
if [ -z "${T050_SKIP_B0:-}" ]; then RUN_ID=t050-b0 vla_residual/run_t050.sh b0; echo "B0 rc=$?"; date -Is; fi
for a in ${T050_SMOKES:-grpo ppo}; do
  T050_EPOCHS=1 T050_VAL=1 T050_SAVE=1 T050_FINAL_REPS=0 RUN_ID=t050-smoke-$a RUN_DIR=$S/$a \
    vla_residual/run_t050.sh "$a" 0 > "$S/$a.log" 2>&1
  echo "smoke $a rc=$?"; date -Is
done
echo PRE_DONE
