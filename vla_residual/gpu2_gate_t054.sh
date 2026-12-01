#!/usr/bin/env bash
# T054 (L1 rule 2026-12-01): GPU work outside the harness runs under flock /outputs/StochRL/gpu2.lock (one at a time
# across T053-T056) and starts only when GPU ${T054_GPU:-2} has >= 18 GB free and no t053-t056 run is queued/running.
# usage: vla_residual/gpu2_gate_t054.sh <command...>
set -uo pipefail
G=${T054_GPU:-2}
exec flock /outputs/StochRL/gpu2.lock bash -c '
  G=$1; shift
  free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$G"; }
  busy() { cat /outputs/StochRL/runs/t05[3-6]-*/STATUS 2>/dev/null | grep -cE "^(queued|running)$"; }
  until [ "$(free_mb)" -ge 18432 ] && [ "$(busy)" -eq 0 ]; do sleep 30; done
  echo "[gpu2_gate] start $(date -Is) free=$(free_mb) MiB: $*"
  "$@"' _ "$G" "$@"
