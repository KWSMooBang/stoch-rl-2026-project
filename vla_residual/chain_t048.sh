#!/usr/bin/env bash
# T048 chain (GPU T048_GPU only (default 0), one run at a time via submit_t048.sh):
#   1. t048-vscore-s0
#   2. wait for the L1 decision file: /outputs/StochRL/t048/GO -> t048-vscore-s1, t048-vscore-s2 ; STOP -> end.
# usage: T048_PRE_GPUH=<stage1+validation+smoke GPU-h> nohup setsid vla_residual/chain_t048.sh > /outputs/StochRL/t048/chain.log 2>&1 &
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
D=/outputs/StochRL/t048
EST=${T048_EST:-1.3}
log() { echo "[$(date -Is)] $*"; }
"$HERE/submit_t048.sh" "t048-vscore-s0:vscore:0:$EST"
log "s0 submitted; waiting for $D/GO or $D/STOP"
until [ -e "$D/GO" ] || [ -e "$D/STOP" ]; do sleep 120; done
if [ -e "$D/STOP" ]; then log "STOP -> end (no s1/s2)"; exit 0; fi
log "GO -> s1, s2"
"$HERE/submit_t048.sh" "t048-vscore-s1:vscore:1:$EST" "t048-vscore-s2:vscore:2:$EST"
log "chain_t048 done"
