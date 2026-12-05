"""T063: paired comparison of a residual run's held-out evaluations against the pi0 base (same 128 seeds, same
pi0 noise per (seed, decision)). Eval steps are found as in t059_metrics.py (all -rN pieces, last complete 128-seed
evaluation per step). Per step and metric (success_once, success_at_end): run, base, paired difference, 95% CI by
paired bootstrap over seeds (10000), wins / losses, exact McNemar p.
usage: python vla_residual/t063_paired.py --run_dir /outputs/StochRL/runs/t063-pi0-grpo-s0 \
         [--base /outputs/StochRL/t063/base_rlinf/eval_episodes.jsonl] [--out <json>]
"""
import argparse
import json
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

from t059_metrics import SEG, TOTAL, pieces, rows


def mcnemar(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--base", default="/outputs/StochRL/t063/base_rlinf/eval_episodes.jsonl")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    base = {r["seed"]: r for r in rows(a.base)}
    _, ds = pieces(a.run_dir)
    evals = {}
    for d in ds:
        ev = defaultdict(dict)
        for r in rows(d / "eval_episodes.jsonl"):
            ev[(r.get("resume_step", 0), r["eval"])].setdefault(r["seed"], r)
        for (rs, k), e in sorted(ev.items()):
            if len(e) >= 128:
                evals[min(TOTAL, SEG * (rs // SEG + 1))] = e
    rng = np.random.default_rng(0)
    out = []
    for step in sorted(evals):
        e = evals[step]
        seeds = sorted(set(e) & set(base))
        row = dict(step=step, n=len(seeds))
        for m in ("success_once", "success_at_end"):
            x = np.array([e[s][m] for s in seeds], float)
            b = np.array([base[s][m] for s in seeds], float)
            dlt = x - b
            bs = dlt[rng.integers(0, len(dlt), (10000, len(dlt)))].mean(1)
            w, l = int((dlt > 0).sum()), int((dlt < 0).sum())
            row[m] = dict(run=round(x.mean(), 4), base=round(b.mean(), 4), diff=round(dlt.mean(), 4),
                          ci95=[round(float(np.quantile(bs, 0.025)), 4), round(float(np.quantile(bs, 0.975)), 4)],
                          wins=w, losses=l, mcnemar_p=round(mcnemar(w, l), 4))
        out.append(row)
    s = json.dumps(out, indent=1)
    print(s)
    if a.out:
        Path(a.out).write_text(s)


if __name__ == "__main__":
    main()
