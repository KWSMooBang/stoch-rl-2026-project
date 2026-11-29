#!/usr/bin/env bash
# T047 chain, physical GPU 1 ONLY (human instruction 2026-11-29; GPU 0/3 forbidden), direct execution (no harness).
#   1. OOD/ID eval of existing checkpoints (B0, GRPO s0/s1/s2, PPO-hold s0) on 9 envs
#   2. PPO s0 retrain = t022-ppo-s0 (exp/vla-residual 47a4d76 worktree, configs/t022_ppo.yaml, seed 0) -> t047-ppo-s0
#   3. eval of t047-ppo-s0 on 9 envs
#   4. (budget left) E0 s0 on the 3 Vision envs
#   5. analysis (CPU)
# Holds the harness lock of GPU 1 while running so the shared queue does not place other jobs on it; before every
# step waits until GPU 1 uses < 1000 MiB. Budget: GPU-h = wall time of the GPU steps (1 GPU), cap T047_BUDGET (5.0).
# usage: nohup setsid vla_residual/t047_chain.sh > /outputs/StochRL/t047/logs/chain.log 2>&1 &
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
OUT=/outputs/StochRL/t047; RAW=$OUT/raw; LOG=$OUT/logs; mkdir -p "$RAW" "$LOG"
G=/outputs/StochRL/runs
BUDGET=${T047_BUDGET:-5.0}
PRE_GPUH=${T047_PRE_GPUH:-0.15}  # probe + smoke before the chain
VR_WT=/workspace/StochRL/.claude/worktrees/vla-residual
export CUDA_VISIBLE_DEVICES=1
UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 1)
ck() { echo "$G/$1/rlinf_logs/$1/checkpoints/global_step_27/actor/model_state_dict/full_weights.pt"; }
ENVS=(PutOnPlateInScene25Main-v3:train PutOnPlateInScene25VisionImage-v1:test PutOnPlateInScene25VisionTexture05-v1:test
      PutOnPlateInScene25Carrot-v1:test PutOnPlateInScene25Instruct-v1:test PutOnPlateInScene25Position-v1:test
      PutOnPlateInScene25EEPose-v1:test PutOnPlateInScene25Plate-v1:test PutOnPlateInScene25VisionWhole05-v1:test)
# (order = budget priority: Plate and VisionWhole05 are the ones the spec drops first, so they run last)
log() { echo "[$(date -Is)] $*"; }
gpuh() { awk '{s+=$2} END {printf "%.3f", s/3600 + '"$PRE_GPUH"'}' "$LOG/gpu_seconds.txt" 2>/dev/null || echo "$PRE_GPUH"; }
over() { awk -v u="$(gpuh)" -v h="$1" -v b="$BUDGET" 'BEGIN{exit !(u+h>b)}'; }
wait_gpu() {
  local n=0
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)" -lt 1000 ]; do
    [ $((n % 30)) -eq 0 ] && log "GPU 1 busy ($(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i 1)); waiting"
    n=$((n+1)); sleep 20
  done
}
step() {  # step <name> <cmd...>: timed GPU step
  local name=$1; shift
  wait_gpu
  local t0=$(date +%s)
  log "START $name (used $(gpuh) GPU-h)"
  "$@" > "$LOG/$name.log" 2>&1; local rc=$?
  local dt=$(( $(date +%s) - t0 ))
  echo "$name $dt $rc" >> "$LOG/gpu_seconds.txt"
  log "END $name rc=$rc ${dt}s (used $(gpuh) GPU-h)"
  return $rc
}

exec {LK}>"/queue/locks/$UUID.lock"
until flock -n "$LK"; do log "harness holds GPU 1 lock; waiting"; sleep 60; done
log "holding harness lock for GPU 1 ($UUID)"

# ---- 1. existing checkpoints
POL1="b0=zero,grpo-s0=$(ck t022-grpo-s0),grpo-s1=$(ck t030-grpo-s1),grpo-s2=$(ck t030-grpo-s2)"
for e in "${ENVS[@]}"; do
  env=${e%%:*}; os=${e##*:}
  pols=$POL1
  case $env in *Plate-v1|*VisionWhole05-v1) est=0.45 ;; *) est=0.35 ;; esac
  # PPO-hold is the first thing to drop; keep it only while the projection (remaining evals + PPO) fits
  if ! over 2.2; then pols="$pols,ppo-hold-s0=$(ck t029-ppo-hold-s0)"; else log "drop PPO-hold on $env (budget)"; fi
  if over "$est"; then log "SKIP $env (budget $(gpuh)+$est > $BUDGET)"; continue; fi
  step "eval1_$env" "$HERE/t047_py.sh" vla_residual.ood_eval --env "$env" --obj_set "$os" --policies "$pols" --out "$RAW"
done

# ---- 2. PPO s0 retrain (same commit/config/seed as t022-ppo-s0)
if [ ! -f "$(ck t047-ppo-s0)" ]; then
  ln -sfn /workspace/stochrl_t042/maniskill_assets "$VR_WT/third_party/RLinf/rlinf/envs/sim/maniskill/assets"
  [ "$(git -C "$VR_WT" rev-parse --short=7 HEAD)" = 47a4d76 ] || { log "vla-residual worktree not at 47a4d76"; exit 6; }
  mkdir -p "$G/t047-ppo-s0"
  git -C "$VR_WT" rev-parse HEAD > "$G/t047-ppo-s0/git_sha"
  echo "direct run (not harness) by T047 chain on GPU 1; cmd: RUN_ID=t047-ppo-s0 vla_residual/run.sh ppo 0" > "$G/t047-ppo-s0/meta.txt"
  echo running > "$G/t047-ppo-s0/STATUS"
  step train_ppo env RUN_ID=t047-ppo-s0 RUN_DIR="$G/t047-ppo-s0" bash -c "cd '$VR_WT' && vla_residual/run.sh ppo 0"
  rc=$?
  [ $rc -eq 0 ] && echo done > "$G/t047-ppo-s0/STATUS" || echo failed > "$G/t047-ppo-s0/STATUS"
fi

# ---- 3. PPO eval
if [ -f "$(ck t047-ppo-s0)" ]; then
  for e in "${ENVS[@]}"; do
    env=${e%%:*}; os=${e##*:}
    if over 0.1; then log "SKIP ppo eval $env (budget)"; continue; fi
    step "eval_ppo_$env" "$HERE/t047_py.sh" vla_residual.ood_eval --env "$env" --obj_set "$os" \
      --policies "ppo-s0=$(ck t047-ppo-s0)" --out "$RAW"
  done
else
  log "no t047-ppo-s0 checkpoint -> PPO evals skipped"
fi

# ---- 4. optional E0 on Vision envs
for env in PutOnPlateInScene25VisionImage-v1 PutOnPlateInScene25VisionTexture05-v1 PutOnPlateInScene25VisionWhole05-v1; do
  [ -f "$RAW/PutOnPlateInScene25Main-v3__train__b0.json" ] || break
  if over 0.12; then log "SKIP E0 $env (budget)"; continue; fi
  step "eval_e0_$env" "$HERE/t047_py.sh" vla_residual.ood_eval --env "$env" --obj_set test \
    --policies "e0-s0=$(ck t032-grpo-e0-s0):zero_vlm" --out "$RAW"
done
# E0 needs its ID reference too (cheap)
if [ -f "$RAW/PutOnPlateInScene25VisionImage-v1__test__e0-s0.json" ] && ! over 0.12; then
  step eval_e0_ID "$HERE/t047_py.sh" vla_residual.ood_eval --env PutOnPlateInScene25Main-v3 --obj_set train \
    --policies "e0-s0=$(ck t032-grpo-e0-s0):zero_vlm" --out "$RAW"
fi

flock -u "$LK"
log "GPU part done; total $(gpuh) GPU-h"
cd "$WT" && /workspace/StochRL/.claude/worktrees/repcritic/.venv/bin/python -m vla_residual.analyze_t047 --raw "$RAW" --out "$OUT" \
  > "$LOG/analyze.log" 2>&1 && log "analysis written to $OUT" || log "analysis failed (see $LOG/analyze.log)"
echo "$(gpuh)" > "$OUT/gpu_h_total.txt"
log "chain done"
