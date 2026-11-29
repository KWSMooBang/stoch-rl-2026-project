#!/usr/bin/env bash
# T045 chain (GPU 0 only, one run at a time via submit_t045.sh):
#   1. t045-crn-s0
#   2. wait for the L1 decision file: /outputs/StochRL/t045/GO -> t045-crn-s1, t045-crn-s2 ; STOP -> end.
# usage: T045_PRE_GPUH=<stage1+validation+smoke GPU-h> nohup setsid vla_residual/chain_t045.sh > /outputs/StochRL/t045/chain.log 2>&1 &
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
D=/outputs/StochRL/t045
EST=${T045_EST:-1.3}
log() { echo "[$(date -Is)] $*"; }
"$HERE/submit_t045.sh" "t045-crn-s0:crn:0:$EST"
log "s0 submitted; waiting for $D/GO or $D/STOP"
until [ -e "$D/GO" ] || [ -e "$D/STOP" ]; do sleep 120; done
if [ -e "$D/STOP" ]; then log "STOP -> end (no s1/s2)"; exit 0; fi
log "GO -> s1, s2"
"$HERE/submit_t045.sh" "t045-crn-s1:crn:1:$EST" "t045-crn-s2:crn:2:$EST"
log "chain_t045 done"
