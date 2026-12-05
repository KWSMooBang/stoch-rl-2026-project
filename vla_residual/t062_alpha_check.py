"""T062 alpha-scale check (CPU): the alpha tensor ResidualRoboTwinEnv builds from the env yaml (+ alpha_scale override).
Re-executes the exact constructor lines of rt_core (extracted from the source, not retyped) on the composed vla_residual
config and compares against the T059 construction (no alpha_scale key) byte for byte.
usage: python vla_residual/t062_alpha_check.py > /outputs/StochRL/t062/alpha_check.json
"""
import json
import re
from pathlib import Path

import torch
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
ADIM = 14
src = (HERE / "rt_core.py").read_text()
m = re.search(r"( +self\.alpha_cpu = torch\.tensor.*?\n)( +self\.alpha_cpu = self\.alpha_cpu \* self\.alpha_scale\n)",
              src, re.S)
block = "\n".join(l[8:] for l in m.group(0).splitlines())   # dedent the 8-space method body


class S:   # stands in for `self`
    pass


def build(vr):
    self = S()
    exec(block, dict(torch=torch, ADIM=ADIM, float=float), dict(self=self, vr=vr))
    return self.alpha_cpu


yaml = OmegaConf.load(HERE / "configs/env/vla_residual_robotwin.yaml").vla_residual
t059 = torch.tensor([float(a) for a in yaml.alpha], dtype=torch.float32)   # T059 constructor (no alpha_scale)
out = {}
for sc in (None, 1.0, 0.5, 2.0):
    vr = OmegaConf.merge(yaml, {} if sc is None else {"alpha_scale": sc})
    a = build(vr)
    out[str(sc)] = dict(alpha=[float(x) for x in a],
                        bitwise_equal_t059=bool(a.numpy().tobytes() == t059.numpy().tobytes()),
                        ratio_to_t059=sorted({round(float(x), 6) for x in a / t059}))
print(json.dumps(out, indent=1))
