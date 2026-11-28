#!/usr/bin/env bash
# T046 chain (GPU 0 only, one run at a time via submit_t046.sh):
#   1. t046-noise-s0
#   2. wait for the L1 decision file: /outputs/StochRL/t046/GO -> t046-noise-s1, t046-noise-s2 ; STOP -> end.
# usage: T046_PRE_GPUH=<stage1+validation+smoke GPU-h> nohup setsid vla_residual/chain_t046.sh > /outputs/StochRL/t046/chain.log 2>&1 &
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
D=/outputs/StochRL/t046
EST=${T046_EST:-1.3}
log() { echo "[$(date -Is)] $*"; }
"$HERE/submit_t046.sh" "t046-noise-s0:noise:0:$EST"
log "s0 submitted; waiting for $D/GO or $D/STOP"
until [ -e "$D/GO" ] || [ -e "$D/STOP" ]; do sleep 120; done
if [ -e "$D/STOP" ]; then log "STOP -> end (no s1/s2)"; exit 0; fi
log "GO -> s1, s2"
"$HERE/submit_t046.sh" "t046-noise-s1:noise:1:$EST" "t046-noise-s2:noise:2:$EST"
log "chain_t046 done"
