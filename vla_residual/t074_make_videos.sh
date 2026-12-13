#!/usr/bin/env bash
# T074: all presentation videos from the rendered frames (CPU only). RoboTwin: main = front camera + head-camera
# inset, secondary = head camera only (headcam/). ManiSkill (if rendered): policy camera + render camera.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${T058_PY:-/workspace/data0/t058/venv/bin/python}
F=/workspace/data0/t074; O=/outputs/StochRL/t074
mkdir -p "$O/headcam"
for s in ${RT_SEEDS:-100100042 100100033 100100052 100100034}; do
  "$PY" "$HERE/t074_compose.py" --base $F/rt/base/s$s --res $F/rt/grpo30/s$s --cam front --pip_cam head \
    --badge_y 0.78 --badge_x 0.62 --out $O/rt_seed${s}_side_by_side
  "$PY" "$HERE/t074_compose.py" --base $F/rt/base/s$s --res $F/rt/grpo30/s$s --cam head \
    --badge_y 0.5 --out $O/headcam/rt_seed${s}_side_by_side_headcam
done
for e in ${MS_EIDS:-467203}; do
  [ -f $F/ms/grpo27/e$e/meta_render1.json ] || continue
  "$PY" "$HERE/t074_compose.py" --base $F/ms/base/e$e --res $F/ms/grpo27/e$e --cam main --pip_cam render \
    --pip_label "simulator view" --pip_w 176 --badge_y 0.92 --badge_x 0.5 --flash_s 0.25 --out $O/ms_eid${e}_side_by_side
done
