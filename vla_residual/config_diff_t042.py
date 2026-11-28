"""T042: diff of fully composed Hydra configs, E2 (saved overrides of t022-grpo-s0 / t030-grpo-s1,s2, composed with
this branch's configs, flag at default) vs T042 (run_t042.sh overrides). Prints only differing lines.
usage: EMBODIED_PATH=third_party/RLinf/examples/embodiment python -m vla_residual.config_diff_t042 > t042_config_diff.txt
"""
import difflib
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
CKPT = "/workspace/stochrl_t042/stage1/rlt_ckpt.pt"


def comp(ov):
    with initialize_config_dir(config_dir=str(HERE / "configs"), version_base="1.1"):
        return OmegaConf.to_yaml(compose(config_name="t022_grpo", overrides=ov), resolve=False).splitlines()


for e2, seed in (("t022-grpo-s0", 0), ("t030-grpo-s1", 1), ("t030-grpo-s2", 2)):
    ov = [x.strip() for x in open(f"/outputs/StochRL/runs/{e2}/t022_overrides.txt")][3:]
    new = f"t042-rlt-s{seed}"
    ov2 = [x.replace(e2, new) for x in ov] + [f"env.train.vla_residual.rlt_ckpt={CKPT}",
                                              f"env.eval.vla_residual.rlt_ckpt={CKPT}"]
    a, b = comp(ov), comp(ov2)
    print(f"### {e2} (E2) vs {new} (RLT)")
    for line in difflib.unified_diff(a, b, lineterm="", n=0):
        if line.startswith(("---", "+++", "@@")):
            continue
        print(line)
