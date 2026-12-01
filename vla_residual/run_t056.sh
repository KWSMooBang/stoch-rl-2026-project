#!/usr/bin/env bash
# T056 AR(1) / OU exploration noise.
#   sweep         : stage 1, no training. vla_residual.t056_stage1 (mu = 0, 24 train states x 8, rho {0,.5,.8} x
#                   log sigma {-1.5,-2.0} + B0) -> $RUN_DIR/sweep, then analyze_t056 (CPU) -> /outputs/StochRL/t056/.
#   ou <rho> <ls> : stage 2. E2 (t022_grpo, = t022-grpo-s0 config) with ONE change, the exploration noise:
#                   actor.model.vr_ou.rho=<rho> (AR(1), exact log-prob with eps_{t-1} from the env obs ou_prev) and the
#                   initial log std <ls> (all 7 dims; -1.5 = E2). env.{train,eval}.vla_residual.ou_obs=True carries eps.
#                   Logging-only extras as T046: T045 rollout logs + save_interval 9 + VR_LOG_LOGSTD.
# usage: vla_residual/run_t056.sh sweep
#        vla_residual/run_t056.sh ou <seed> <rho> <logstd> [extra hydra overrides (smoke only)]
set -uo pipefail
MODE=${1:?mode}; shift
HERE=$(cd "$(dirname "$0")" && pwd); WT=$(dirname "$HERE")
# GPU: physical 0 or 2 only (T056 spec 2026-12-01 + L1 amendment: GPU 1 = lab_UNITAS-RL, GPU 3+ forbidden).
# Checked before any CUDA init; run.sh enforces the same list via VR_ALLOWED_GPUS.
export VR_ALLOWED_GPUS="0 2"
case " $VR_ALLOWED_GPUS " in
  *" ${CUDA_VISIBLE_DEVICES:-none} "*) ;;
  *) echo "[t056] REFUSE: CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES:-}' (allowed: $VR_ALLOWED_GPUS)"; exit 3 ;;
esac
PY=${T022_PY:-/workspace/StochRL/.claude/worktrees/repcritic/.venv/bin/python}
RLINF=$WT/third_party/RLinf
export VR_ASSETS=${VR_ASSETS:-/workspace/stochrl_t016/maniskill_assets}
ln -sfn "$VR_ASSETS" "$RLINF/rlinf/envs/sim/maniskill/assets"
T56=/outputs/StochRL/t056
case $MODE in
  sweep)
    export RUN_DIR=${RUN_DIR:-/workspace/stochrl_t056/scratch/sweep}
    mkdir -p "$RUN_DIR" "$T56"
    export PYTHONPATH=$RLINF:$WT${PYTHONPATH:+:$PYTHONPATH}
    export VK_ICD_FILENAMES=$WT/repcritic/vulkan/nvidia_icd.json VK_DRIVER_FILES=$WT/repcritic/vulkan/nvidia_icd.json
    export TOKENIZERS_PARALLELISM=false HF_HOME=${HF_HOME:-/cache/huggingface} RC_POLICY_MB=${RC_POLICY_MB:-8}  # VR_ALLOWED_GPUS exported above (rc_common guard)
    cd "$WT"
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES"
    T0=$(date +%s)
    "$PY" -m vla_residual.t056_stage1 --out "$RUN_DIR/sweep" "$@"
    RC=$?
    echo "[t056] sweep rc=$RC wall=$(( $(date +%s) - T0 ))s"
    [ $RC -eq 0 ] || exit $RC
    rm -rf "$T56/sweep"; cp -r "$RUN_DIR/sweep" "$T56/sweep"
    CUDA_VISIBLE_DEVICES="" "$PY" -m vla_residual.analyze_t056 --dir "$T56/sweep" --ko "$T56/sweep_ko.md"
    exit $?
    ;;
  ou)
    SEED=${1:?seed}; RHO=${2:?rho}; LS=${3:?logstd}; shift 3
    export RUN_ID=${RUN_ID:-t056-ou-s$SEED}
    export RUN_DIR=${RUN_DIR:-/workspace/stochrl_t056/scratch/$RUN_ID}
    export VR_LOG_LOGSTD=1
    mkdir -p "$RUN_DIR"
    LSV="[$LS,$LS,$LS,$LS,$LS,$LS,$LS]"
    "$HERE/run.sh" grpo "$SEED" "actor.model.vr_ou.rho=$RHO" "actor.model.vr_init.init_logstd=$LSV" \
      env.train.vla_residual.ou_obs=True env.eval.vla_residual.ou_obs=True \
      env.train.vla_residual.log_rollouts=True runner.save_interval=${T056_SAVE:-9} "$@"
    RC=$?
    cd "$WT" && PYTHONPATH=$RLINF:$WT CUDA_VISIBLE_DEVICES="" "$PY" -m vla_residual.t045_metrics \
      --run_dir "$RUN_DIR" || echo "[t056] t045_metrics failed (training rc $RC)" >&2
    PYTHONPATH=$RLINF:$WT CUDA_VISIBLE_DEVICES="" "$PY" -m vla_residual.t046_metrics \
      --run_dir "$RUN_DIR" || echo "[t056] t046_metrics failed (training rc $RC)" >&2
    exit $RC
    ;;
  *) echo "[t056] unknown mode $MODE" >&2; exit 2 ;;
esac
