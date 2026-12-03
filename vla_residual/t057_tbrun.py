"""T057: selected SAC scalars (per epoch) of a run dir's RLinf tensorboard log."""
import glob
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

TAGS = ["train/sac/alpha", "train/actor/entropy", "train/actor/q_pi", "train/critic/q_data", "train/sac/critic_loss",
        "env/success_once"]
for d in sys.argv[1:]:
    f = sorted(glob.glob(f"{d}/rlinf_logs/tensorboard/events*"))[0]
    ea = EventAccumulator(f, size_guidance={"scalars": 0})
    ea.Reload()
    print(d)
    for t in TAGS:
        if t in ea.Tags()["scalars"]:
            s = ea.Scalars(t)
            print(f"  {t}: " + " ".join(f"{x.step}:{x.value:.4g}" for x in s if x.step >= 26))
