"""T046 stage-1 analysis (CPU): per exploration-width condition, training-regime success rate, within-group
outcome variance s2, informative-group fraction (groups neither all 0 nor all 1 = nonzero GRPO advantage), with
95% bootstrap CIs over states (groups; 2000 resamples, paired across conditions), plus paired differences vs S15.
Pre-registered choice: highest informative fraction; among conditions whose CI overlaps the best one's CI take the
widest exploration (larger mean log std over the 7 dims); if S15 is chosen use S20 (reduction experiment).
usage: python -m vla_residual.analyze_t046 --dir /outputs/StochRL/t046/stage1
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def stats(y):
    k = y.sum(1)
    return dict(success=y.mean(), s2=y.var(1, ddof=1).mean(), info=((k > 0) & (k < y.shape[1])).mean(),
                all0=(k == 0).mean(), all1=(k == y.shape[1]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args()
    d = Path(a.dir)
    meta = json.loads((d / "meta.json").read_text())
    by = defaultdict(lambda: defaultdict(list))
    for line in open(d / "episodes.jsonl"):
        r = json.loads(line)
        by[r["cond"]][r["eid"]].append(int(r["once"]))
    eids = meta["eids"]
    conds = [c for c in meta["conds"] if c in by]
    Y = {c: np.array([by[c][e] for e in eids], float) for c in conds}  # (n_states, 8)

    rng = np.random.default_rng(0)
    idx = [rng.integers(0, len(eids), len(eids)) for _ in range(a.n_boot)]
    res = {}
    for c in conds:
        pt = stats(Y[c])
        bs = [stats(Y[c][i]) for i in idx]
        res[c] = {k: dict(est=float(v), ci=[float(np.percentile([b[k] for b in bs], q)) for q in (2.5, 97.5)])
                  for k, v in pt.items()}
        res[c]["logstd"] = meta["conds"][c]
        res[c]["mean_logstd"] = float(np.mean(meta["conds"][c]))
        if c != "S15" and "S15" in Y:
            res[c]["vs_S15"] = {}
            for k in ("success", "s2", "info"):
                diff = [stats(Y[c][i])[k] - stats(Y["S15"][i])[k] for i in idx]
                res[c]["vs_S15"][k] = dict(est=float(pt[k] - stats(Y["S15"])[k]),
                                           ci=[float(np.percentile(diff, q)) for q in (2.5, 97.5)])
    best = max(conds, key=lambda c: res[c]["info"]["est"])
    lo, hi = res[best]["info"]["ci"]
    overl = [c for c in conds if res[c]["info"]["ci"][0] <= hi and res[c]["info"]["ci"][1] >= lo]
    pick = max(overl, key=lambda c: res[c]["mean_logstd"])
    final = "S20" if pick == "S15" else pick
    res["_choice"] = dict(best_info=best, ci_overlap=overl, widest_overlap=pick, chosen=final,
                          chosen_logstd=meta["conds"].get(final, None))
    (d / "sweep.json").write_text(json.dumps(res, indent=1))
    print("cond   arm/grip  success            s2                 info               all0/all1")
    for c in conds:
        r = res[c]

        def f(k):
            return f"{r[k]['est']:.3f} [{r[k]['ci'][0]:.2f},{r[k]['ci'][1]:.2f}]"

        print(f"{c:6s} {r['logstd'][0]:+.1f}/{r['logstd'][6]:+.1f} {f('success')}  {f('s2')}  {f('info')}  "
              f"{r['all0']['est']:.2f}/{r['all1']['est']:.2f}")
        if "vs_S15" in r:
            print("        vs S15: " + "  ".join(f"{k} {v['est']:+.3f} [{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}]"
                                            for k, v in r["vs_S15"].items()))
    print("choice:", res["_choice"])


if __name__ == "__main__":
    main()
