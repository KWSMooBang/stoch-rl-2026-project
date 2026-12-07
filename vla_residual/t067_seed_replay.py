"""T067: replay the train initial-state stream of a run from its own logged episode lengths.

rt_core.ResidualRoboTwinEnv draws GRPO group seeds and the pi0.5 flow noise from ONE generator (self.gen), so the seed
of group k depends on how many pi0.5 calls (= episode lengths) happened before it. The residual exploration noise is
sampled in the rollout worker without a fixed seed, so two runs with the same seed diverge after the first group whose
outcomes differ. This script re-implements _draw_seeds + _noise consumption (train split, 4 envs, resume step 0) and
checks that, given a run's logged episode lengths, it reproduces that run's logged seeds exactly. Reproducing both
t059 GRPO (G = 8) and a T067 run with the same function = same group-composition procedure.
usage: python vla_residual/t067_seed_replay.py --run_dir <dir> --group_size G [--updates 1] [--seed 0]
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_core import load_seeds  # noqa: E402

B, MAX_DEC, NOISE_SHAPE = 4, 4, (50, 32)   # pi0.5 action_horizon 50, action_dim 32 (rt_core.noise_shape)


def replay(decs_per_epoch, g, seed):
    pool = load_seeds("train")
    gen = torch.Generator().manual_seed(1000003 * seed)
    grp_seed, grp_left, out = None, 0, []
    for decs in decs_per_epoch:
        if g > B:
            if grp_left == 0:
                grp_seed = pool[int(torch.randint(0, len(pool), (1,), generator=gen))]
                grp_left = g // B
            grp_left -= 1
            s = [grp_seed] * B
        else:
            ng = max(1, -(-B // g))
            pick = torch.randint(0, len(pool), (ng,), generator=gen).tolist()
            s = torch.tensor([pool[p] for p in pick]).repeat_interleave(g)[:B].tolist()
        out.append(s)
        torch.randn(B, *NOISE_SHAPE, generator=gen)            # reset obs
        for st in range(1, MAX_DEC):                             # post-step obs of envs still running
            k = sum(d > st for d in decs)
            if k:
                torch.randn(k, *NOISE_SHAPE, generator=gen)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--group_size", type=int, required=True)
    ap.add_argument("--updates", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = [json.loads(x) for x in (Path(a.run_dir) / "train_episodes.jsonl").read_text().splitlines() if x.strip()]
    rows = [r for r in rows if r.get("resume_step", 0) == 0][:64 * a.updates]
    ep = [rows[i:i + B] for i in range(0, len(rows), B)]
    sim = replay([[r["dec"] for r in e] for e in ep], a.group_size, a.seed)
    logged = [sorted(r["seed"] for r in e) for e in ep]
    ok = [sorted(s) == l for s, l in zip(sim, logged)]
    res = dict(run=Path(a.run_dir).name, group_size=a.group_size, epochs=len(ep), match=sum(ok), all_match=all(ok),
               first_mismatch=None if all(ok) else ok.index(False))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
