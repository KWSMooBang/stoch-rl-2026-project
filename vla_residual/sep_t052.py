"""T052 score separation on held-out rollouts (B0 and t022-grpo-s0, 128 ids, eval noise rep 0, 16 decisions without
termination; rows from eval_episodes.jsonl with dist_log). -> /outputs/StochRL/t052/sep/separation.json

Per source: p(s_T) (state after decision 16) and max_t p over the 17 decision-boundary states for successes
(success_once) and failures; the GRPO failure score 0.5 p(s_T) (median / IQR); failure categories
(never grasped / grasped then lost / grasped at T off the plate / grasped at T over the plate); whether failure ranks
follow real progress: Spearman(p_T, -d_xy_T) among failures grasped at T, and category medians ordered
never < lost < off-plate < over-plate.
Note: in eval, successes keep running after the first success, so their p(s_T) is the state at decision 16, not the
success state (the GRPO score of a success is 1 regardless).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

D = Path("/outputs/StochRL/t052/sep")


def qs(x):
    x = np.asarray(x, float)
    if not len(x):
        return None
    return dict(n=int(len(x)), mean=float(x.mean()), p10=float(np.percentile(x, 10)), p25=float(np.percentile(x, 25)),
                median=float(np.median(x)), p75=float(np.percentile(x, 75)), p90=float(np.percentile(x, 90)),
                min=float(x.min()), max=float(x.max()))


def spearman(a, b):
    if len(a) < 3:
        return None
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def one(rows):
    s = [r for r in rows if r["success_once"]]
    f = [r for r in rows if not r["success_once"]]
    cat = dict(never_grasped=[r for r in f if not r["gever"]], grasped_lost=[r for r in f if r["gever"] and not r["gT"]],
               grasped_T_off_plate=[r for r in f if r["gT"] and not r["xyT"]],
               grasped_T_over_plate=[r for r in f if r["gT"] and r["xyT"]])
    cm = {k: (float(np.median([r["pT"] for r in v])) if v else None) for k, v in cat.items()}
    order = [cm[k] for k in cat if cm[k] is not None]
    gT = [r for r in f if r["gT"]]
    return dict(
        n=len(rows), once=float(np.mean([r["success_once"] for r in rows])),
        end=float(np.mean([r["success_at_end"] for r in rows])),
        success=dict(pT=qs([r["pT"] for r in s]), pmax=qs([r["pmax"] for r in s])),
        fail=dict(pT=qs([r["pT"] for r in f]), pmax=qs([r["pmax"] for r in f]), score=qs([0.5 * r["pT"] for r in f]),
                  score_iqr=(float(np.percentile([0.5 * r["pT"] for r in f], 75) - np.percentile([0.5 * r["pT"] for r in f], 25))
                             if f else None),
                  gap_to_success_median=float(np.median([1 - 0.5 * r["pT"] for r in f])) if f else None),
        fail_categories={k: dict(n=len(v), pT=qs([r["pT"] for r in v]), dxyT=qs([r["dxyT"] for r in v]),
                                 dtcpT=qs([r["dtcpT"] for r in v])) for k, v in cat.items()},
        fail_category_median_order_increasing=bool(all(a <= b for a, b in zip(order, order[1:]))),
        spearman_pT_vs_neg_dxy_fail_grasped_T=spearman([r["pT"] for r in gT], [-r["dxyT"] for r in gT]),
        spearman_pT_vs_neg_dtcp_fail_not_grasped_T=spearman([r["pT"] for r in f if not r["gT"]],
                                                            [-r["dtcpT"] for r in f if not r["gT"]]),
        end_fail_hold_over_plate_frac=float(np.mean([r["gT"] and r["xyT"] for r in rows if not r["success_at_end"]]))
        if any(not r["success_at_end"] for r in rows) else None)


def main():
    out = {}
    for d in sorted(D.iterdir()):
        f = d / "eval_episodes.jsonl"
        if d.is_dir() and f.exists():
            rows = [json.loads(l) for l in open(f) if l.strip()]
            if rows and "pT" in rows[0]:
                out[d.name] = one(rows)
    out["definition"] = __doc__
    (D / "separation.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "definition"}, indent=1))


if __name__ == "__main__":
    main()
