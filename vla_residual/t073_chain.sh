#!/usr/bin/env bash
# T073: all GPU work of the u30 re-analysis, sequentially on physical GPU 5 OUTSIDE the harness.
# Human instruction 2026-12-11: GPU 5 only (GPU 0/1/2/4 = T070-T072, GPU 3 never).
# Locks held for the WHOLE chain: /outputs/StochRL/gpu5.lock and the harness's /queue/locks/<GPU-5 uuid>.lock
# (non-blocking); GPU 5 memory < 1000 MiB re-checked under the locks, else exit 75 before any work.
# Jobs (each logs start / end / GPU-h to /outputs/StochRL/t073/offharness.log; budget check before each job):
#   rt-g0/g1/g2/p0 : logged held-out re-eval (VR_DEC_LOG=1, first 64 seeds, = t064_eval.sh rt branch) of the T065
#                    step-30 checkpoints via run_t073.sh + final_eval.py
#   A2-grpo30      : t060_decomp.py (unchanged) conditions A-D + D2 x4 on T065 grpo-s0 step 30, 16 train states (seed 60)
# usage: vla_residual/t073_chain.sh [job ...]   (default: all, in the order above)
set -uo pipefail
G=5
HERE=$(cd "$(dirname "$0")" && pwd)
P=/outputs/StochRL; T=$P/t073; LOG=$T/offharness.log
D65=/workspace/data0/t065/ckpt
BUDGET=2.5
mkdir -p "$T/eval" "$T/decomp" /workspace/data0/t073/r /workspace/data0/t073/ckpt_eval
ck() { echo "$D65/t065-$1-u54/rlinf_logs/t065-$1-u54/checkpoints/global_step_30"; }
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G | tr -dc '0-9'; }
log() { echo "[$(date -Is)] [t073 chain] $*" | tee -a "$T/chain.log"; }
all_h() { awk '$3=="end" {for(i=1;i<=NF;i++) if ($i ~ /^gpu_h=/) {split($i,a,"="); s+=a[2]}} END {printf "%.3f", s+0}' "$LOG" 2>/dev/null || echo 0; }

UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $G | tr -d ' ')
exec 7>"$P/gpu$G.lock"; flock -n 7 || { log "gpu$G.lock busy"; exit 75; }
exec 6>"/queue/locks/$UUID.lock"; flock -n 6 || { log "harness lock of GPU $G busy"; exit 75; }
[ "$(used)" -lt 1000 ] || { log "GPU $G in use ($(used) MiB)"; exit 75; }
log "locks held (gpu$G.lock, /queue/locks/$UUID.lock), used $(used) MiB"

timed() {   # timed <tag> <cmd...>
  local tag=$1; shift
  local T0 T1 RC
  if awk -v u="$(all_h)" -v b=$BUDGET 'BEGIN{exit !(u+0.3>b)}'; then log "STOP before $tag: GPU-h $(all_h) + 0.3 > $BUDGET"; exit 7; fi
  T0=$(date +%s); echo "$(date -Is) $tag start gpu=$G (used $(used) MiB)" >> "$LOG"; log "start $tag"
  "$@" 6>&- 7>&-
  RC=$?
  T1=$(date +%s)
  echo "$(date -Is) $tag end rc=$RC wall_s=$((T1-T0)) gpu_h=$(awk -v s=$((T1-T0)) 'BEGIN{printf "%.3f", s/3600}')" >> "$LOG"
  log "end $tag rc=$RC wall_s=$((T1-T0))"
  return $RC
}

rt_eval() {   # rt_eval <tag> <algo> <ckpt dir>
  local tag=$1 algo=$2 c=$3 o=$T/eval/$1
  [ -f "$o/final_eval_rlinf.json" ] && { log "skip $tag (done)"; return 0; }
  mkdir -p "$o"; echo "$c" > "$o/checkpoint.txt"
  CUDA_VISIBLE_DEVICES=$G VR_ALLOWED_GPUS=$G VR_DEC_LOG=1 VR_SKIP_METRICS=1 VR_ENTRY=$HERE/final_eval.py \
    VR_DEC_LOG_STRIDE=2 RUN_ID=t073-$tag RUN_DIR=$o T059_NO_RESUME=1 T059_CKPT_ROOT=/workspace/data0/t073/ckpt_eval \
    T059_RAY_ROOT=/workspace/data0/t073/r "$HERE/run_t073.sh" "$algo" 0 \
    env.eval.vla_residual.n_eval=64 env.eval.rollout_epoch=16 "runner.resume_dir=$c" > "$o/stdout.log" 2>&1
}

decomp() {
  [ -f "$T/decomp/grpo30/wall_s.txt" ] && { log "skip A2-grpo30 (done)"; return 0; }
  CUDA_VISIBLE_DEVICES=$G "$HERE/t073_py.sh" "$HERE/t060_decomp.py" \
    --policy "$(ck grpo-s0)/actor/model_state_dict/full_weights.pt" --name grpo30 \
    --conds A,B,C,D --repeat_d 4 --out "$T/decomp" > "$T/decomp/grpo30_stdout.log" 2>&1
}

JOBS=("$@"); [ ${#JOBS[@]} -eq 0 ] && JOBS=(rt-g0 rt-g1 rt-g2 rt-p0 A2-grpo30)
for j in "${JOBS[@]}"; do
  case $j in
    rt-g0) timed $j rt_eval $j grpo "$(ck grpo-s0)" ;;
    rt-g1) timed $j rt_eval $j grpo "$(ck grpo-s1)" ;;
    rt-g2) timed $j rt_eval $j grpo "$(ck grpo-s2)" ;;
    rt-p0) timed $j rt_eval $j ppo "$(ck ppo-s0)" ;;
    A2-grpo30) timed $j decomp ;;
    *) log "unknown job $j"; exit 2 ;;
  esac || { log "job $j failed; stop"; exit 1; }
done
log "chain done, T073 GPU-h $(all_h)"
