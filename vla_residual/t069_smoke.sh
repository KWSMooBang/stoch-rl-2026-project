#!/usr/bin/env bash
# T069 smoke: 1 update (pi0, seed 0, default PPO) on GPU <G>, eval 1 rollout epoch (4 episodes; the runner always
# evaluates at the last step). Holds gpu<G>.lock + the harness /queue/locks/<uuid>.lock like t069_offrun.sh; GPU-h is
# logged to /outputs/StochRL/t069/offharness.log (counts toward the T069 cap). No checkpoint is written (save every 3),
# so run_t069.sh's final checkpoint check exits 6 even when RLinf rc=0: judge by "segment 1 rc=" in segments.txt.
# usage: vla_residual/t069_smoke.sh <gpu 0|1|2> [algo=ppo]
set -uo pipefail
G=${1:?gpu}; ALGO=${2:-ppo}
case " 0 1 2 " in *" $G "*) ;; *) echo "GPU $G not allowed" >&2; exit 2 ;; esac
HERE=$(cd "$(dirname "$0")" && pwd)
P=/outputs/StochRL; T=$P/t069; mkdir -p "$T"
ID=t069-smoke-$ALGO-g$G
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$G" | tr -dc '0-9'; }
UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$G" | tr -d ' ')
exec 7>"$P/gpu$G.lock"; flock -n 7 || { echo "gpu$G.lock busy" >&2; exit 75; }
exec 6>"/queue/locks/$UUID.lock"; flock -n 6 || { echo "harness lock busy" >&2; exit 75; }
[ "$(used)" -lt 1000 ] || { echo "GPU $G in use" >&2; exit 75; }
RD=$T/smoke_g$G; mkdir -p "$RD"
T0=$(date +%s); echo "$(date -Is) $ID start gpu=$G (used $(used) MiB)" >> "$T/offharness.log"
CUDA_VISIBLE_DEVICES=$G RUN_ID=$ID RUN_DIR=$RD T059_TOTAL=1 T059_NO_RESUME=1 \
  "$HERE/run_t069.sh" "$ALGO" 0 env.eval.rollout_epoch=1 > "$RD/stdout.log" 2>&1 6>&- 7>&-
RC=$?; T1=$(date +%s)
echo "$(date -Is) $ID end gpu=$G rc=$RC wall_s=$((T1-T0)) gpu_h=$(awk -v s=$((T1-T0)) 'BEGIN{printf "%.3f", s/3600}')" >> "$T/offharness.log"
exit $RC
