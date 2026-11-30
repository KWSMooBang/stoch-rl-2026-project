#!/usr/bin/env bash
# T052 pre-training GPU work outside the harness, physical GPU ${T052_GPU:-1} (0 or 1 only), sequential:
#   sep   : held-out 128-episode RLinf evaluation (eval-only entry final_eval.py, rep 0 = in-training eval noise) with
#           dist_log for B0 (no checkpoint) and t022-grpo-s0 (global_step_27) -> /outputs/StochRL/t052/sep/<name>/
#   smoke : 1-update grpo / ppo runs with the T052 changes (val + save at update 1, 32 eval episodes)
# usage: vla_residual/pre_t052.sh [sep] [smoke]   (log lines "wall=Ns" are summed into the budget)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
D=/outputs/StochRL/t052
G=${T052_GPU:-1}
case $G in 0|1) ;; *) echo "REFUSE GPU $G"; exit 3 ;; esac
export CUDA_VISIBLE_DEVICES=$G
log() { echo "[$(date -Is)] $*"; }
free_g() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$G '$1==g && $2<1000 {f=1} END {print f+0}'; }
waitg() { until [ "$(free_g)" -eq 1 ]; do sleep 30; done; }
ln -sfn "${VR_ASSETS:-/workspace/stochrl_t016/maniskill_assets}" "$(dirname "$HERE")/third_party/RLinf/rlinf/envs/sim/maniskill/assets"
CK22=/outputs/StochRL/runs/t022-grpo-s0/rlinf_logs/t022-grpo-s0/checkpoints/global_step_27
sep() {  # sep <name> <ckpt|->
  local name=$1 ck=$2 out=$D/sep/$1 extra=()
  [ "$ck" != - ] && extra=("runner.resume_dir=$ck")
  rm -rf "$out"; mkdir -p "$out"; : > "$out/eval_episodes.jsonl"
  waitg; local T0; T0=$(date +%s)
  RUN_DIR=$out RUN_ID=t052-sep-$name VR_SKIP_METRICS=1 VR_ENTRY=$HERE/final_eval.py "$HERE/run.sh" grpo 0 \
    runner.logger.log_path="$out/rlinf_logs" "${extra[@]}" env.eval.vla_residual.eval_noise_rep=0 \
    env.eval.vla_residual.dist_log=True > "$out/final_eval.log" 2>&1
  log "sep $name rc=$? episodes=$(wc -l < "$out/eval_episodes.jsonl") wall=$(( $(date +%s) - T0 ))s"
}
smoke() {  # smoke <algo>
  local a=$1 out=$D/smoke_$1
  rm -rf "$out"; waitg; local T0; T0=$(date +%s)
  RUN_ID=t052-smoke-$a RUN_DIR=$out "$HERE/run_t052.sh" "$a" 0 runner.max_epochs=1 runner.val_check_interval=1 \
    runner.save_interval=1 env.eval.rollout_epoch=1 > "$D/smoke_$a.log" 2>&1
  log "smoke $a rc=$? wall=$(( $(date +%s) - T0 ))s"
}
STEPS=("$@"); [ ${#STEPS[@]} -eq 0 ] && STEPS=(sep smoke)
for step in "${STEPS[@]}"; do
  case $step in
    sep) sep b0 -; sep t022-grpo-s0 "$CK22" ;;
    smoke) smoke grpo; smoke ppo ;;
  esac
done
