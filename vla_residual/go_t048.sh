#!/usr/bin/env bash
# T048 driver: pre_t048.sh (env / held-out checks + smoke, outside the harness) -> gate -> chain_t048.sh.
# GPU = T048_GPU (default 0, task spec). Gate: val/env.json all_pass and smoke rc 0 with metrics.json["t048"]
# (>= 3 updates). Otherwise writes /outputs/StochRL/t048/PRE_FAILED and stops (nothing submitted).
# usage: nohup setsid vla_residual/go_t048.sh > /outputs/StochRL/t048/go.log 2>&1 &
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
D=/outputs/StochRL/t048
PY=${T022_PY:-/workspace/StochRL/.claude/worktrees/repcritic/.venv/bin/python}
log() { echo "[$(date -Is)] $*"; }
"$HERE/pre_t048.sh" >> "$D/pre.log" 2>&1
ok=$("$PY" - <<'PYEOF'
import json, pathlib
D = pathlib.Path("/outputs/StochRL/t048")
try:
    e = json.load(open(D / "val/env.json"))["all_pass"]
    m = json.load(open(D / "smoke/metrics.json"))
    s = m.get("return_code") == 0 and "t048" in m and len(m["t048"]["per_update"]) >= 3
    print(int(bool(e and s)))
except Exception:
    print(0)
PYEOF
)
# GPU-h spent outside the harness = wall of the GPU steps logged in pre.log (unit check is CPU)
PRE=$(grep -oE "wall=[0-9]+s" "$D/pre.log" | tr -dc '0-9\n' | awk '{s+=$1} END {printf "%.2f", s/3600}')
log "gate ok=$ok pre_gpuh=$PRE"
if [ "$ok" != 1 ]; then touch "$D/PRE_FAILED"; log "PRE_FAILED -> stop"; exit 1; fi
T048_PRE_GPUH=$PRE exec "$HERE/chain_t048.sh" >> "$D/chain.log" 2>&1
