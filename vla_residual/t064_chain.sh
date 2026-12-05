#!/usr/bin/env bash
# T064: sequential logged re-evaluations on GPU 0 (each job takes /outputs/StochRL/gpu0.lock via t064_eval.sh).
# Stops at the first failure.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
E=$HERE/t064_eval.sh
D59=/workspace/data0/t059/ckpt; D60=/workspace/data0/t060/ckpt; R=/outputs/StochRL/runs
ck59() { echo "$D59/$1/rlinf_logs/$1/checkpoints/global_step_27"; }
ck60() { echo "$D60/$1/rlinf_logs/$1/checkpoints/global_step_27"; }
ckms() { echo "$R/$1/rlinf_logs/$1/checkpoints/global_step_27"; }
run() { echo "[chain] $(date -Is) start $2"; "$E" "$@"; rc=$?; echo "[chain] $(date -Is) end $2 rc=$rc"; [ $rc -eq 0 ] || exit $rc; }
run 0 ms-g0 ms grpo "$(ckms t022-grpo-s0)"
run 0 rt-base rt grpo
run 0 rt-g1 rt grpo "$(ck60 t060-grpo-s1)"
run 0 rt-g2 rt grpo "$(ck60 t060-grpo-s2)"
run 0 rt-p0 rt ppo "$(ck59 t059-adjust_bottle-ppo-s0)"
run 0 ms-b0 ms grpo
run 0 ms-g1 ms grpo "$(ckms t030-grpo-s1)"
run 0 ms-g2 ms grpo "$(ckms t030-grpo-s2)"
echo "[chain] all done"
