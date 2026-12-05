#!/usr/bin/env bash
# T063 gate part 1 (single process per step, no Ray), frozen pi0 base, run under t063_offharness.sh:
#   1. direct clean, held-out eval seeds 0-63          -> clean SFT check (RLinf 76.56%) + alpha (0.1 x q90 rule)
#   2. direct rand, train seeds 0-63                   -> VLM layer-17 head-image feature standardization stats
#   3. direct rand, held-out 0-15 and wrapper (u = 0) rand held-out 0-15 -> residual-0 = base parity
#   4. GRPO group identity (8 sub-envs, one seed, DR rand)
# usage: vla_residual/t063_offharness.sh gate1 vla_residual/t063_gate1.sh
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
O=/outputs/StochRL/t063/base
mkdir -p "$O"
P="$HERE/t063_py.sh"
PY=${T058_PY:-/workspace/data0/t058/venv/bin/python}
"$P" "$HERE/t058_base.py" --mode direct --dr clean --n 64 --B 4 --out "$O" || exit 11
"$P" "$HERE/t058_base.py" --mode direct --dr rand --split train --n 64 --B 4 --out "$O" || exit 12
"$PY" "$HERE/t063_stats.py" alpha "$O/stats_direct_clean_E50_eval0_n64_r0.npz" | tee "$O/alpha.json"
"$PY" "$HERE/t063_stats.py" feat "$O/stats_direct_rand_E50_train0_n64_r0.npz" "$HERE/feat_stats_rt_pi0_vlm17_head.npz" || exit 13
"$P" "$HERE/t058_base.py" --mode direct --dr rand --n 16 --B 4 --out "$O" || exit 14
"$P" "$HERE/t058_base.py" --mode wrapper --dr rand --n 16 --B 4 --out "$O" || exit 15
T063_GROUP_OUT=$O/group_check.json "$P" "$HERE/t058_group_check.py" || exit 16
echo "[t063] gate1 done"
