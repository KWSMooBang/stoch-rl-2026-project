"""T058: GRPO group reproducibility - 8 sub-envs reset with one seed must start from the same scene (DR rand)."""
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vla_residual import rt_core as R  # noqa: E402

R.setup_env_vars()
rt = R.RTBatch(8, "rand")
out = {}
for seed in R.load_seeds("train")[:2]:
    obs = rt.reset(list(range(8)), [seed] * 8)
    st, im, wr = obs["states"], obs["main_images"].float(), obs["wrist_images"].float()
    out[seed] = dict(
        state_max_diff=float((st - st[0:1]).abs().max()),
        head_img_max_diff=float((im - im[0:1]).abs().max()),
        wrist_img_max_diff=float((wr - wr[0:1]).abs().max()),
        instr_same=len(set(obs["task_descriptions"])) == 1,
        bottle_pose_max_diff=float(max(
            abs(torch.tensor(rt.venv.envs[i].task.bottle.get_pose().p) - torch.tensor(
                rt.venv.envs[0].task.bottle.get_pose().p)).max() for i in range(8))))
print("[t058] GROUP", json.dumps(out), flush=True)
json.dump(out, open(os.environ.get("T063_GROUP_OUT", "/outputs/StochRL/t058/group_check.json"), "w"), indent=1)
