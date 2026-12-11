#!/usr/bin/env bash
# T071 smoke: resume t069-pi0-ppo-s0 from its update-27 checkpoint (copied, source read only) and train 1 update
# (27 -> 28) on GPU 2, eval 1 rollout epoch (4 episodes; the runner evaluates at the last step), checkpoint at 28
# (train end). Same run_t069.sh path as t071_offrun.sh (T059_CKPT_ROOT / T059_TOTAL / T059_RAY_ROOT).
# Holds gpu2.lock + the harness /queue/locks/<uuid>.lock; GPU-h -> /outputs/StochRL/t071/offharness.log (counts
# toward the T071 cap). usage: vla_residual/t071_smoke.sh
set -uo pipefail
G=2; ALGO=ppo; SEED=0
SRC=/workspace/data0/t069/ckpt_runs/t069-pi0-ppo-s0/rlinf_logs/t069-pi0-ppo-s0/checkpoints/global_step_27
HERE=$(cd "$(dirname "$0")" && pwd)
P=/outputs/StochRL; T=$P/t071; mkdir -p "$T"
ID=t071-smoke-ppo-s0
CKR=/workspace/data0/t071/ckpt_runs
CKDIR=$CKR/$ID/rlinf_logs/$ID/checkpoints
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$G" | tr -dc '0-9'; }
UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$G" | tr -d ' ')
exec 7>"$P/gpu$G.lock"; flock -n 7 || { echo "gpu$G.lock busy" >&2; exit 75; }
exec 6>"/queue/locks/$UUID.lock"; flock -n 6 || { echo "harness lock busy" >&2; exit 75; }
[ "$(used)" -lt 1000 ] || { echo "GPU $G in use" >&2; exit 75; }
RD=$T/smoke; mkdir -p "$RD" "$CKDIR"
[ -e "$CKDIR/global_step_27" ] || cp -a "$SRC" "$CKDIR/global_step_27"
T0=$(date +%s); echo "$(date -Is) $ID start gpu=$G (used $(used) MiB)" >> "$T/offharness.log"
CUDA_VISIBLE_DEVICES=$G RUN_ID=$ID RUN_DIR=$RD T059_CKPT_ROOT=$CKR T059_TOTAL=28 T059_RAY_ROOT=/workspace/data0/t071/r \
  VR_SKIP_METRICS=1 "$HERE/run_t069.sh" "$ALGO" "$SEED" env.eval.rollout_epoch=1 > "$RD/stdout.log" 2>&1 6>&- 7>&-
RC=$?; T1=$(date +%s)
echo "$(date -Is) $ID end gpu=$G rc=$RC wall_s=$((T1-T0)) gpu_h=$(awk -v s=$((T1-T0)) 'BEGIN{printf "%.3f", s/3600}')" >> "$T/offharness.log"
exit $RC
