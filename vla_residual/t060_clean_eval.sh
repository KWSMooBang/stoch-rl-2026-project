#!/usr/bin/env bash
# T060 A3: clean evaluation (RoboTwin demo_clean = rt_core DR preset "clean": no background / clutter / light
# randomization, RLinf's evaluation setting) of base / a T059 checkpoint on the SAME 128 held-out seeds and pi0.5
# noise (eval seed 1000, noise rep 0) as the T059 in-training eval. Same code path: RLinf + final_eval.py
# (eval-only entry) through run_t059.sh (4 envs x 32, pi0.5 micro-batch 4, deterministic residual mean).
# Both env groups get dr=clean so train and eval share ONE RTBatch (no extra renderers; the train env is unused).
# usage (inside t060_offharness.sh, GPU 0): vla_residual/t060_clean_eval.sh <tag> <grpo|ppo> [global_step dir]
#   no checkpoint -> zero-initialised residual mean = frozen pi0.5 base
set -uo pipefail
TAG=${1:?tag}; ALGO=${2:?algo}; CK=${3:-}
HERE=$(cd "$(dirname "$0")" && pwd)
OUTD=/outputs/StochRL/t060/clean/$TAG
mkdir -p "$OUTD"
EXTRA=(env.eval.vla_residual.dr=clean env.train.vla_residual.dr=clean)
[ -n "$CK" ] && EXTRA+=("runner.resume_dir=$CK")
echo "$CK" > "$OUTD/checkpoint.txt"
RUN_ID=t060-clean-$TAG RUN_DIR=$OUTD VR_ENTRY=$HERE/final_eval.py VR_SKIP_METRICS=1 T059_NO_RESUME=1 \
  T059_CKPT_ROOT=/workspace/data0/t060/ckpt_eval T059_RAY_ROOT=/workspace/data0/t060/r \
  "$HERE/run_t059.sh" "$ALGO" 0 "${EXTRA[@]}"
