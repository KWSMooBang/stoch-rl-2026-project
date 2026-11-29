#!/usr/bin/env bash
# T049 chain (GPU 0 or 1 only, one run at a time via submit_t049.sh):
#   1. t049-maxv-s0
#   2. wait for the L1 decision file: /outputs/StochRL/t049/GO -> t049-maxv-s1, t049-maxv-s2 ; STOP -> end.
# usage: T049_PRE_GPUH=<validation+smoke GPU-h> nohup setsid vla_residual/chain_t049.sh > /outputs/StochRL/t049/chain.log 2>&1 &
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
D=/outputs/StochRL/t049
EST=${T049_EST:-1.3}
log() { echo "[$(date -Is)] $*"; }
"$HERE/submit_t049.sh" "t049-maxv-s0:vmax:0:$EST"
log "s0 submitted; waiting for $D/GO or $D/STOP"
until [ -e "$D/GO" ] || [ -e "$D/STOP" ]; do sleep 120; done
if [ -e "$D/STOP" ]; then log "STOP -> end (no s1/s2)"; exit 0; fi
log "GO -> s1, s2"
"$HERE/submit_t049.sh" "t049-maxv-s1:vmax:1:$EST" "t049-maxv-s2:vmax:2:$EST"
log "chain_t049 done"
