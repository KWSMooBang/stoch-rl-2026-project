"""T070: hydra overrides of each T070 run vs its original run (the original's last segment file t059_overrides_segN.txt).

For a run that has started, its own t059_overrides_seg1.txt is used; otherwise the overrides are rebuilt exactly as
run_t070.sh writes them (algo, seed, config, COMMON with the given GPU, resume_dir, max_epochs, queue overrides).
Expected differences only: placement GPU, logger path / experiment name, resume_dir, max_epochs.
usage: python vla_residual/t070_override_diff.py [--queue /outputs/StochRL/t070/queue_initial.txt] [--gpu 0]
"""
import argparse
from pathlib import Path

RUNS = Path("/outputs/StochRL/runs")
ORIG = {  # T070 run -> original run dir holding the step-19..27 segment overrides
    "t070-pi05-grpo-s0-u30eval": "t059-adjust_bottle-grpo-s0", "t070-pi05-grpo-s1-u30eval": "t060-grpo-s1",
    "t070-pi05-grpo-s2-u30eval": "t060-grpo-s2", "t070-pi05-ppo-s0-u30eval": "t059-adjust_bottle-ppo-s0",
    "t070-pi05-ppo-s1-u30eval": "t062-ppo-s1", "t070-pi05-ppo-s2-u30eval": "t062-ppo-s2",
    "t070-grpo-sig25-s0-u30": "t060-grpo-sig25-s0", "t070-grpo-sig25-s1-u30": "t062-grpo-sig25-s1",
    "t070-grpo-sig05-s0-u30": "t060-grpo-sig05-s0", "t070-grpo-sig05-s1-u30": "t062-grpo-sig05-s1-r1",
    "t070-grpo-alpha05-s0-u30": "t062-grpo-alpha05-s0", "t070-grpo-alpha2-s0-u30": "t062-grpo-alpha2-s0-r1",
    "t070-grpo-g4-s0-u30": "t067-grpo-g4-s0", "t070-grpo-g16-s0-u30": "t067-grpo-g16-s0",
}
EXPECTED = ("+cluster.component_placement=", "runner.logger.log_path=", "runner.logger.experiment_name=",
            "runner.resume_dir=", "runner.max_epochs=")


def last_seg(d):
    f = sorted(d.glob("t059_overrides_seg*.txt"), key=lambda p: int(p.stem.split("seg")[-1]))
    return f[-1].read_text().split("\n") if f else None


def rebuild(rid, algo, seed, src, extra, gpu):
    ck = f"/workspace/data0/t070/ckpt/{rid}"
    resume = src if src.endswith("global_step_30") else f"{ck}/rlinf_logs/{rid}/checkpoints/global_step_27"
    return [algo, seed, f"t059_{algo}", "~cluster.component_placement",
            f"+cluster.component_placement={{actor:{gpu},env:{gpu},rollout:{gpu}}}", f"runner.logger.log_path={ck}/rlinf_logs",
            f"runner.logger.experiment_name={rid}", f"actor.seed={seed}", f"env.train.seed={seed}", "env.eval.seed=1000",
            f"runner.resume_dir={resume}", "runner.max_epochs=30", *extra, ""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", default="/outputs/StochRL/t070/queue_initial.txt")
    ap.add_argument("--gpu", default="0")
    a = ap.parse_args()
    q = Path(a.queue)
    if not q.exists():
        q = Path("/outputs/StochRL/t070/queue.txt")
    bad = 0
    for ln in q.read_text().splitlines():
        f = ln.split()
        if not f:
            continue
        rid, mode, algo, seed, _est, src, extra = f[0], f[1], f[2], f[3], f[4], f[5], f[6:]
        own = last_seg(RUNS / rid) if (RUNS / rid).exists() else None
        new = own or rebuild(rid, algo, seed, src, extra, a.gpu)
        old = last_seg(RUNS / ORIG[rid])
        old_s, new_s = [x for x in old if x], [x for x in new if x]
        only_old = [x for x in old_s if x not in new_s]
        only_new = [x for x in new_s if x not in old_s]
        unexpected = [x for x in only_old + only_new if not x.startswith(EXPECTED)]
        bad += bool(unexpected)
        print(f"## {rid} ({mode}) vs {ORIG[rid]} [{'own file' if own else 'rebuilt'}]")
        for x in only_old:
            print(f"  - {x}")
        for x in only_new:
            print(f"  + {x}")
        print(f"  unexpected: {unexpected or 'none'}")
    print(f"runs with unexpected differences: {bad}")


if __name__ == "__main__":
    main()
