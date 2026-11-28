#!/bin/bash
cd /workspace/StochRL/.claude/worktrees/wm-gate
PY=/workspace/StochRL/.claude/worktrees/repcritic/.venv/bin/python
export CUDA_VISIBLE_DEVICES=
for f in 0 1 2 3 4; do for s in 0 1; do
  $PY -m wmgate.t040repro --fold $f --seed $s --threads 14 > /workspace/stochrl_t043/logs/t040repro_${f}_s${s}.log 2>&1 &
done; done
wait
echo ALLDONE
