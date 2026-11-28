"""T044 analysis (CPU, saved logs only).

Per run (T044 bank runs and E2 = t022-grpo-s0, t030-grpo-s1, t030-grpo-s2):
  - held-out 128 once / end (metrics.json, last evaluation) and pre-registered seed-0 gate (once >= 0.72 and end >= 0.60)
  - train-time success by start category (train_episodes.jsonl: cat 0 = C0 ... 4 = C4), overall and per third of training
  - zero-advantage group fraction: GRPO groups (8 episodes of one start state) whose 8 outcomes are all equal
    (all fail -> 'zero_fail', all succeed -> 'zero_succ'); by category. E2 groups = 8 consecutive lines with one eid.
  - episodes and executed decisions (sum over episodes of dec - d0) vs E2 (same rollout slots / updates)
Preservation / regression vs B0: vla_residual/analyze_t032.py --alt <bank runs>.
  python vla_residual/analyze_t044.py --runs t044-bank-s0 [--out /outputs/StochRL/t044/analysis]
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np

RUNS = "/outputs/StochRL/runs"
E2 = ["t022-grpo-s0", "t030-grpo-s1", "t030-grpo-s2"]
CATN = ["C0", "C1", "C2", "C3", "C4"]


def resolve(run_id):
    for c in [run_id] + [f"{run_id}-r{n}" for n in range(1, 21)]:
        m = os.path.join(RUNS, c, "metrics.json")
        if os.path.exists(m) and json.load(open(m)).get("return_code") == 0:
            return c
    return None


def groups(rows):
    """-> list of (cat, d0, [outcomes]) for complete 8-episode groups."""
    g = defaultdict(list)
    if rows and "n_reset" in rows[0]:
        for r in rows:
            g[(r["n_reset"], r["slot"] // 8)].append(r)
    else:  # E2: one fresh random train id per group (finish order interleaves groups) -> group by eid, 8 at a time
        cnt = defaultdict(int)
        for r in rows:
            g[(r["eid"], cnt[r["eid"]] // 8)].append(r)
            cnt[r["eid"]] += 1
    out = []
    for v in g.values():
        if len(v) == 8:
            out.append((v[0].get("cat", 0), v[0].get("d0", 0), [bool(x["success_once"]) for x in v]))
    return out


def run_stats(rid):
    rows = [json.loads(l) for l in open(os.path.join(RUNS, rid, "train_episodes.jsonl"))]
    m = json.load(open(os.path.join(RUNS, rid, "metrics.json")))
    n = len(rows)
    out = dict(run=rid, heldout_once=m.get("heldout_success_once"), heldout_end=m.get("heldout_success_at_end"),
               n_episodes=n, executed_decisions=int(sum(r["dec"] - r.get("d0", 0) for r in rows)))
    out["gate_once>=0.72_end>=0.60"] = bool(out["heldout_once"] is not None and out["heldout_once"] >= 0.72
                                            and out["heldout_end"] >= 0.60)
    cats = defaultdict(list)
    for i, r in enumerate(rows):
        cats[r.get("cat", 0)].append((i * 3 // max(n, 1), bool(r["success_once"])))
    out["train_success_by_cat"] = {CATN[c]: dict(n=len(v), all=round(float(np.mean([s for _, s in v])), 3),
                                                 thirds=[round(float(np.mean([s for t, s in v if t == k])), 3)
                                                         if any(t == k for t, _ in v) else None for k in range(3)])
                                   for c, v in sorted(cats.items())}
    G = groups(rows)
    zf = lambda gs: dict(n=len(gs), zero_adv=round(float(np.mean([len(set(o)) == 1 for _, _, o in gs])), 3) if gs else None,  # noqa: E731
                         zero_fail=round(float(np.mean([not any(o) for _, _, o in gs])), 3) if gs else None,
                         zero_succ=round(float(np.mean([all(o) for _, _, o in gs])), 3) if gs else None)
    out["groups_all"] = zf(G)
    out["groups_by_cat"] = {CATN[c]: zf([g for g in G if g[0] == c]) for c in sorted({g[0] for g in G})}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="t044-bank-s0,t044-bank-s1,t044-bank-s2")
    ap.add_argument("--out", default="/outputs/StochRL/t044/analysis")
    a = ap.parse_args()
    res = dict(bank={}, E2={})
    for name, ids in (("bank", a.runs.split(",")), ("E2", E2)):
        for r in ids:
            rid = resolve(r)
            if rid is None:
                print(f"[warn] {r}: missing / unfinished")
                continue
            res[name][r] = run_stats(rid)
    for name in ("bank", "E2"):
        v = list(res[name].values())
        if v:
            res[f"{name}_mean"] = dict(once=float(np.mean([x["heldout_once"] for x in v])),
                                       end=float(np.mean([x["heldout_end"] for x in v])),
                                       zero_adv=float(np.mean([x["groups_all"]["zero_adv"] for x in v])),
                                       zero_adv_c0=float(np.mean([x["groups_by_cat"]["C0"]["zero_adv"] for x in v])),
                                       n=len(v))
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "t044_train_stats.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
