"""T058: load the frozen pi0.5 RoboTwin SFT and run one forward on a dummy observation (no simulator)."""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vla_residual import rt_core as R  # noqa: E402

R.setup_env_vars()
t0 = time.time()
vla = R.get_vla()
print("load", round(time.time() - t0, 1), "s mem", round(torch.cuda.memory_allocated() / 1e9, 2), "GB",
      "noise_shape", vla.noise_shape, flush=True)
B = 8
obs = {"main_images": torch.randint(0, 255, (B, 240, 320, 3), dtype=torch.uint8),
       "wrist_images": torch.randint(0, 255, (B, 2, 240, 320, 3), dtype=torch.uint8),
       "states": torch.zeros(B, 14), "task_descriptions": ["Lift the bottle head-up from the table."] * B}
g = torch.Generator().manual_seed(0)
z = vla.noise(B, g)
t0 = time.time()
a, f = vla.act(obs, z)
torch.cuda.synchronize()
print("act", round(time.time() - t0, 2), "s", tuple(a.shape), tuple(f.shape), "peak",
      round(torch.cuda.max_memory_allocated() / 1e9, 2), "GB", flush=True)
a2, f2 = vla.act(obs, z)
print("deterministic", bool(torch.equal(a, a2)), bool(torch.equal(f, f2)), "a range", float(a.min()), float(a.max()))
