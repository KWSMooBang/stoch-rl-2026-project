"""T050: diff of fully composed Hydra configs, existing E2/T022/T030 runs (their saved t022_overrides.txt)
vs the T050 overrides (run.sh COMMON + run_t050.sh training overrides). Output: unified diff per pair."""
import difflib
import os
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

HERE = os.path.dirname(os.path.abspath(__file__))
CFGDIR = os.path.join(HERE, "configs")
RUNS = "/outputs/StochRL/runs"


def common(gpu, run_dir, run_id, seed):
    return ["~cluster.component_placement", f"+cluster.component_placement={{actor:{gpu},env:{gpu},rollout:{gpu}}}",
            f"runner.logger.log_path={run_dir}/rlinf_logs", f"runner.logger.experiment_name={run_id}",
            f"actor.seed={seed}", f"env.train.seed={seed}", "env.eval.seed=1000"]


def old(run_id):
    lines = open(os.path.join(RUNS, run_id, "t022_overrides.txt")).read().splitlines()
    return lines[2], lines[3:]


def comp(cfg, ov):
    with initialize_config_dir(config_dir=CFGDIR, version_base="1.1"):
        c = compose(config_name=cfg, overrides=ov)
    return OmegaConf.to_yaml(c, resolve=False).splitlines()


def main():
    pairs = [("t022-grpo-s0", "grpo", 0), ("t030-grpo-s1", "grpo", 1), ("t030-grpo-s2", "grpo", 2),
             ("t022-ppo-s0", "ppo", 0), ("t022-ppo-s1", "ppo", 1), ("t030-ppo-s2", "ppo", 2)]
    out = ["# T050 composed-config diff: existing run (its t022_overrides.txt) vs T050 run of the same algo/seed.",
           "# Expected differences: runner.max_epochs 27->66, val_check_interval 9->11, save_interval 27->11,",
           "# plus run bookkeeping (log_path, experiment_name, GPU placement index)."]
    for rid, algo, seed in pairs:
        if not os.path.exists(os.path.join(RUNS, rid, "t022_overrides.txt")):
            out.append(f"### {rid}: no t022_overrides.txt, skipped")
            continue
        cfg, ov_old = old(rid)
        nid = f"t050-{algo}-s{seed}"
        ov_new = common(1, f"{RUNS}/{nid}", nid, seed) + ["runner.max_epochs=66", "runner.val_check_interval=11",
                                                          "runner.save_interval=11"]
        a, b = comp(cfg, ov_old), comp(f"t022_{algo}", ov_new)
        d = list(difflib.unified_diff(a, b, rid, nid, n=0, lineterm=""))
        out.append(f"### {rid} ({cfg}) vs {nid}")
        out += d if d else ["(identical)"]
    txt = "\n".join(out) + "\n"
    sys.stdout.write(txt)


if __name__ == "__main__":
    main()
