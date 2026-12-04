#!/usr/bin/env bash
# T061 stage 1, GPU batch C (one gpu0.lock hold): per task: checks, base held-out 128 (2 envs), stats/alpha,
# residual-0 parity (wrapper, 16 seeds), 1-update RLinf smoke.
V=$(cd "$(dirname "$0")" && pwd)
O=/outputs/StochRL/t061/base
jobs=()
for T in place_container_plate:pcp handover_block:hb; do
  TASK=${T%%:*}; S=${T##*:}
  jobs+=("$TASK $V/t061_checks.py --n_rep_eps 8 --B 2")
  jobs+=("$TASK $V/t058_base.py --mode direct --dr rand --exec_len 25 --n 128 --B 2 --out $O --tag ${S}_direct")
  jobs+=("$TASK $V/t061_stats.py $O/stats_${S}_direct.npz $TASK")
  jobs+=("$TASK $V/t058_base.py --mode wrapper --dr rand --exec_len 25 --n 16 --B 2 --out $O --tag ${S}_wrapper16")
  jobs+=("$TASK $V/t061_smoke.sh 1 2")
done
exec "$V/t061_gpu_batch.sh" "${1:-C}" "${jobs[@]}"
