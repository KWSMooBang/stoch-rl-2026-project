#!/usr/bin/env bash
# T064: one logged held-out re-evaluation (VR_DEC_LOG=1 -> $RUN_DIR/declog/*.npz) of a trained residual or the base,
# out of harness, under the 2026-12-05 GPU rule: GPU in {0,4,5} only, wrapped in flock /outputs/StochRL/gpu<N>.lock,
# start only when that GPU has >= 20 GB free. Appends start/end/GPU-h to /outputs/StochRL/t064/offharness.log.
# Eval path = final_eval.py (RLinf eval-only entry; deterministic residual mean, eval seed 1000, noise rep 0).
# usage: vla_residual/t064_eval.sh <gpu> <tag> <rt|ms> <algo> [global_step dir]   (no dir -> base / B0)
set -uo pipefail
G=${1:?gpu}; TAG=${2:?tag}; KIND=${3:?rt|ms}; ALGO=${4:?algo}; CK=${5:-}
case $G in 0|4|5) ;; *) echo "[t064] REFUSE gpu $G (allowed 0 4 5)" >&2; exit 3 ;; esac
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=/outputs/StochRL; LOCK=$OUT/gpu$G.lock; LOG=$OUT/t064/offharness.log
OUTD=$OUT/t064/eval/$TAG
mkdir -p "$OUT/t064" "$OUTD" /workspace/data0/t064/r
free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$G" | tr -dc '0-9'; }
until [ "$(free)" -ge 20480 ]; do sleep 60; done
exec 9>"$LOCK"; flock 9
until [ "$(free)" -ge 20480 ]; do sleep 60; done
echo "$CK" > "$OUTD/checkpoint.txt"
EXTRA=(); [ -n "$CK" ] && EXTRA+=("runner.resume_dir=$CK")
T0=$(date +%s); echo "$(date -Is) $TAG start gpu=$G (free $(free) MiB)" >> "$LOG"
export CUDA_VISIBLE_DEVICES=$G VR_ALLOWED_GPUS="$G" VR_DEC_LOG=1 VR_SKIP_METRICS=1 VR_ENTRY=$HERE/final_eval.py
if [ "$KIND" = rt ]; then
  # first 64 held-out seeds (pool[:64]), RLinf default DR (rand) = the T059/T060 in-training eval setting
  VR_DEC_LOG_STRIDE=2 RUN_ID=t064-$TAG RUN_DIR=$OUTD T059_NO_RESUME=1 T059_CKPT_ROOT=/workspace/data0/t064/ckpt_eval \
    T059_RAY_ROOT=/workspace/data0/t064/r "$HERE/run_t059.sh" "$ALGO" 0 \
    env.eval.vla_residual.n_eval=64 env.eval.rollout_epoch=16 "${EXTRA[@]}" > "$OUTD/stdout.log" 2>&1
else
  # first 64 held-out ids (2 x 32 envs; GPU-h budget), eval noise rep 0 (= in-training eval)
  VR_DEC_LOG_STRIDE=4 RUN_ID=$TAG RUN_DIR=$OUTD VR_RAY_ROOT=/workspace/data0/t064/r \
    "$HERE/run.sh" "$ALGO" 0 env.eval.vla_residual.n_eval=64 env.eval.rollout_epoch=2 "${EXTRA[@]}" > "$OUTD/stdout.log" 2>&1
fi
RC=$?
T1=$(date +%s)
echo "$(date -Is) $TAG end rc=$RC wall_s=$((T1-T0)) gpu_h=$(awk -v s=$((T1-T0)) 'BEGIN{printf "%.3f", s/3600}')" >> "$LOG"
exit $RC
