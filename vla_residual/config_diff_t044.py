"""T044: diff of fully composed Hydra configs, E2 (saved overrides of t022-grpo-s0 / t030-grpo-s1,s2, composed with
this branch's configs, reset_bank at default null) vs T044 (run_t044.sh overrides). Prints only differing lines.
usage: EMBODIED_PATH=third_party/RLinf/examples/embodiment python -m vla_residual.config_diff_t044 > vla_residual/t044_config_diff.txt
"""
import difflib
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
BANK = HERE / "t044_bank.json"


def comp(ov):
    with initialize_config_dir(config_dir=str(HERE / "configs"), version_base="1.1"):
        return OmegaConf.to_yaml(compose(config_name="t022_grpo", overrides=ov), resolve=False).splitlines()


for e2, seed in (("t022-grpo-s0", 0), ("t030-grpo-s1", 1), ("t030-grpo-s2", 2)):
    ov = [x.strip() for x in open(f"/outputs/StochRL/runs/{e2}/t022_overrides.txt")][3:]
    new = f"t044-bank-s{seed}"
    ov2 = [x.replace(e2, new) for x in ov] + [
        f"env.train.vla_residual.reset_bank={{path:'{BANK}',p_c0:0.5,w:{{C1:1.0,C2:1.0,C3:1.0,C4:1.0}}}}"]
    a, b = comp(ov), comp(ov2)
    print(f"### {e2} (E2) vs {new} (reset bank)")
    for line in difflib.unified_diff(a, b, lineterm="", n=0):
        if line.startswith(("---", "+++", "@@")):
            continue
        print(line)
