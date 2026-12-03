#!/usr/bin/env bash
# T057 SAC/DAgger diagnosis + re-runs. Thin wrapper over run.sh (T022 path) with
#   - GPU guard (human 2026-12-03): physical GPU 2; GPU 0 only while /outputs/StochRL/t058/GPU0_RESERVED is absent;
#     never 1 or 3+. Checked before any CUDA init; exit 3 -> the chain resubmits as <run_id>-rN.
#   - entry vla_residual/t057_entry.py (optional pre-training held-out evals: VR_T057_PRE_EVAL=det,stoch)
#   - VR_EVAL_MODE_FILE / VR_DIAG exported BEFORE run.sh starts the Ray head (Ray workers inherit the env).
# usage: vla_residual/run_t057.sh <sac|crossq|dagger> <seed> [extra hydra overrides]
set -uo pipefail
ALGO=${1:?algo}; SEED=${2:?seed}; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
if [ -e /outputs/StochRL/t058/GPU0_RESERVED ]; then export VR_ALLOWED_GPUS="2"; else export VR_ALLOWED_GPUS="0 2"; fi
case " $VR_ALLOWED_GPUS " in
  *" ${CUDA_VISIBLE_DEVICES:-none} "*) ;;
  *) echo "[t057] REFUSE: CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}' (allowed: $VR_ALLOWED_GPUS)"; exit 3 ;;
esac
export RUN_ID=${RUN_ID:-t057-$ALGO-s$SEED}
export RUN_DIR=${RUN_DIR:-/workspace/stochrl_t057/scratch/$RUN_ID}
mkdir -p "$RUN_DIR"
export VR_ENTRY=$HERE/t057_entry.py
export VR_EVAL_MODE_FILE=$RUN_DIR/eval_mode.txt
export VR_DIAG=${VR_DIAG:-1}
exec "$HERE/run.sh" "$ALGO" "$SEED" "$@"
