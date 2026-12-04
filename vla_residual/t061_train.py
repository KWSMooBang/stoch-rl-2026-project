"""T061 RLinf train entry = t059_train.py, except that the in-training eval runs only at the run's scheduled eval
steps (multiples of val_check_interval, and the final step T061_GLOBAL_TOTAL), not at every process-segment end.

Why: run_t061b.sh restarts Ray + RLinf every 3 updates (OOM fix: the env worker = OFT 15 GB + renderers peaks at the
24 GB cap), so a segment end (RLinf's is_train_end) is no longer an eval step. Eval / checkpoint schedule of the run
is unchanged: eval at 9 / 18 / 27, checkpoint every 3 (save_interval) and at each segment end (also a multiple of 3).
"""
import os
import runpy
import sys

import rlinf.runners.embodied_runner as er
from rlinf.utils import runner_utils

GLOBAL_TOTAL = int(os.environ["T061_GLOBAL_TOTAL"])


def check_progress(step, max_steps, val_check_interval, save_interval, limit_val_batches, run_time_exceeded=False):
    is_validation_enabled = limit_val_batches != 0 and val_check_interval > 0
    is_train_end = step == max_steps
    run_val = runner_utils.safe_is_divisible(step, val_check_interval) or step == GLOBAL_TOTAL or run_time_exceeded
    run_val &= is_validation_enabled
    save_model = (runner_utils.safe_is_divisible(step, save_interval) or is_train_end or run_time_exceeded)
    save_model &= save_interval > 0
    return run_val, save_model, is_train_end


er.check_progress = check_progress

if __name__ == "__main__":
    target = os.path.join(os.environ["EMBODIED_PATH"], "train_embodied_agent.py")
    sys.argv[0] = target
    runpy.run_path(target, run_name="__main__")
