"""T059: RLinf train entry = examples/embodiment/train_embodied_agent.py unchanged, except that the driver-side
`check_progress` used by EmbodiedRunner drops RLinf's `save_interval % val_check_interval == 0` assert.

T059 needs a checkpoint every 3 updates (resume after a crash) while keeping the T058 held-out eval schedule
(val_check_interval 9 + last step). The eval / save decisions are otherwise identical to RLinf's (same function body).
The runner lives in the driver (not a Ray actor), so a module-level patch here reaches it (T050 final_eval.py).
usage (via run_t059.sh): VR_ENTRY=vla_residual/t059_train.py (default there)
"""
import os
import runpy
import sys

import rlinf.runners.embodied_runner as er
from rlinf.utils import runner_utils


def check_progress(step, max_steps, val_check_interval, save_interval, limit_val_batches, run_time_exceeded=False):
    is_validation_enabled = limit_val_batches != 0 and val_check_interval > 0
    is_train_end = step == max_steps
    run_val = (runner_utils.safe_is_divisible(step, val_check_interval) or is_train_end or run_time_exceeded)
    run_val &= is_validation_enabled
    save_model = (runner_utils.safe_is_divisible(step, save_interval) or is_train_end or run_time_exceeded)
    save_model &= save_interval > 0
    return run_val, save_model, is_train_end


er.check_progress = check_progress

if __name__ == "__main__":
    target = os.path.join(os.environ["EMBODIED_PATH"], "train_embodied_agent.py")
    sys.argv[0] = target
    runpy.run_path(target, run_name="__main__")
