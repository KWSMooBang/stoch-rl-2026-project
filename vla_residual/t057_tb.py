"""T057: dump tensorboard scalars of a run (default: the T022 SAC/DAgger failures) at selected steps."""
import glob
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

runs = sys.argv[1:] or ["t022-sac-s0", "t022-dagger-s0"]
IDX = [0, 1, 2, 5, 10, 20, 29, 30, 31, 32, 35, 40, 60, 100, 109, 110, 111, 200, 329]
for run in runs:
    f = sorted(glob.glob(f"/outputs/StochRL/runs/{run}/rlinf_logs/tensorboard/events*"))[0]
    ea = EventAccumulator(f, size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags()["scalars"]
    print(run, len(tags))
    for t in tags:
        s = ea.Scalars(t)
        vals = [(s[i].step, round(s[i].value, 5)) for i in IDX if i < len(s)]
        print(" ", t, len(s), vals)
