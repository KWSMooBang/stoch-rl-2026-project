#!/usr/bin/env bash
# T057 SAC/DAgger diagnosis + re-runs. Thin wrapper over run.sh (T022 path) with
#   - GPU guard (human 2026-12-03 + L1 amendment): physical GPU 1 (>= 18 GB free) or 2; GPU 0 only while
#     /outputs/StochRL/t058/GPU0_RESERVED is absent; never 3+. Checked before CUDA; exit 3 -> chain resubmits as -rN.
#   - entry vla_residual/t057_entry.py (optional pre-training held-out evals: VR_T057_PRE_EVAL=det,stoch)
#   - VR_EVAL_MODE_FILE / VR_DIAG exported BEFORE run.sh starts the Ray head (Ray workers inherit the env).
#   - variant -> config: sac = t057_sac (stage-2 fix), sac_temp = t057_sac_temp, sac_t022/crossq/dagger = T022 configs
#     (VR_CFG, if set by the caller, wins).
# usage: vla_residual/run_t057.sh <sac|sac_temp|sac_t022|crossq|dagger> <seed> [extra hydra overrides]
set -uo pipefail
VAR=${1:?variant}; SEED=${2:?seed}; shift 2
case $VAR in
  sac) ALGO=sac; : "${VR_CFG:=t057_sac}" ;;
  sac_temp) ALGO=sac; : "${VR_CFG:=t057_sac_temp}" ;;
  sac_t022) ALGO=sac; : "${VR_CFG:=t022_sac}" ;;
  crossq|dagger) ALGO=$VAR ;;
  *) echo "[t057] unknown variant $VAR" >&2; exit 2 ;;
esac
export VR_CFG
HERE=$(cd "$(dirname "$0")" && pwd)
# L1 2026-12-03 (human-approved): GPU 1 also allowed when lab_UNITAS-RL is not using it (>= 18 GB free right before start)
if [ -e /outputs/StochRL/t058/GPU0_RESERVED ]; then export VR_ALLOWED_GPUS="1 2"; else export VR_ALLOWED_GPUS="0 1 2"; fi
case " $VR_ALLOWED_GPUS " in
  *" ${CUDA_VISIBLE_DEVICES:-none} "*) ;;
  *) echo "[t057] REFUSE: CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}' (allowed: $VR_ALLOWED_GPUS)"; exit 3 ;;
esac
if [ "$CUDA_VISIBLE_DEVICES" = 1 ]; then
  F1=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)
  [ "${F1:-0}" -ge 18432 ] || { echo "[t057] REFUSE: GPU 1 free ${F1:-?} MiB < 18432 (UNITAS in use)"; exit 3; }
fi
export RUN_ID=${RUN_ID:-t057-$VAR-s$SEED}
export RUN_DIR=${RUN_DIR:-/workspace/stochrl_t057/scratch/$RUN_ID}
mkdir -p "$RUN_DIR"
export VR_ENTRY=$HERE/t057_entry.py
export VR_EVAL_MODE_FILE=$RUN_DIR/eval_mode.txt
export VR_DIAG=${VR_DIAG:-1}
exec "$HERE/run.sh" "$ALGO" "$SEED" "$@"
