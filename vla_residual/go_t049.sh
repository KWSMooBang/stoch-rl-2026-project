#!/usr/bin/env bash
# T049 driver: pre_t049.sh (env check + smoke, outside the harness, GPU T049_GPU) -> gate -> chain_t049.sh.
# Gate: val/unit.json and val/env.json all_pass, smoke rc 0 with metrics.json["t049"] (>= 3 updates).
# Otherwise writes /outputs/StochRL/t049/PRE_FAILED and stops (nothing submitted).
# usage: nohup setsid vla_residual/go_t049.sh > /outputs/StochRL/t049/go.log 2>&1 &
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
D=/outputs/StochRL/t049
PY=${T022_PY:-/workspace/StochRL/.claude/worktrees/repcritic/.venv/bin/python}
log() { echo "[$(date -Is)] $*"; }
"$HERE/pre_t049.sh" >> "$D/pre.log" 2>&1
ok=$("$PY" - <<'PYEOF'
import json, pathlib
D = pathlib.Path("/outputs/StochRL/t049")
try:
    u = json.load(open(D / "val/unit.json"))["all_pass"]
    e = json.load(open(D / "val/env.json"))["all_pass"]
    m = json.load(open(D / "smoke/metrics.json"))
    s = m.get("return_code") == 0 and "t049" in m and len(m["t049"]["per_update"]) >= 3
    print(int(bool(u and e and s)))
except Exception:
    print(0)
PYEOF
)
# GPU-h spent outside the harness = wall of the GPU steps logged in pre.log (unit check is CPU)
PRE=$(grep -oE "wall=[0-9]+s" "$D/pre.log" | tr -dc '0-9\n' | awk '{s+=$1} END {printf "%.2f", s/3600}')
log "gate ok=$ok pre_gpuh=$PRE"
if [ "$ok" != 1 ]; then touch "$D/PRE_FAILED"; log "PRE_FAILED -> stop"; exit 1; fi
T049_PRE_GPUH=$PRE exec "$HERE/chain_t049.sh" >> "$D/chain.log" 2>&1
