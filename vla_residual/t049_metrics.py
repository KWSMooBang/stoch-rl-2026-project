"""T049: max-V score GRPO diagnostics -> $RUN_DIR/metrics.json["t049"] (CPU, after training). Same layout as t048_metrics.

Score: R = 1 if success else max_t V_hat_end(s_t) (train_episodes.jsonl rows: vs_vmax, vs_v (mean V), vs_score).
Per update (64 train episodes = 8 groups of 8): train_once, zero_adv_frac (all-equal score in a group),
  zero_adv_frac_sparse (all-equal success = E2's definition), dec_to_success, score_mean,
  hacking indicators on FAILED episodes: frac with max V > 0.5, max V median / p90 / mean, mean V,
  score gap of failures to success (1 - max V): median / p10 / min.
Held-out (eval_episodes.jsonl, 128 ids, 16 decisions, no terminations; rows carry vs_vmax over the 16 decision states):
  per evaluation once / end, failed (once false) episodes' max V median / p90 / frac > 0.5, mean V; also end-failures.
summary: mean / first9 / last9 / slope per update of each per-update key. E2 reference as in t048_metrics.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from vla_residual.t048_metrics import E2_RUNS, GS, PER_UPDATE, RUNS, jl, mean, summ
from vla_residual.t048_metrics import per_update as per_update_e2


def q(x, p):
    return float(np.percentile(x, p)) if len(x) else None


def per_update(eps):
    rows = []
    for k in range(len(eps) // PER_UPDATE):
        blk = eps[k * PER_UPDATE:(k + 1) * PER_UPDATE]
        groups = {}
        for e in blk:
            groups.setdefault(e["eid"], []).append(e)
        full = [g for g in groups.values() if len(g) == GS]
        fail = [e for e in blk if not e["success_once"]]
        fm = [e["vs_vmax"] for e in fail]
        gap = [1.0 - v for v in fm]
        rows.append(dict(
            update=k + 1, n_groups=len(full), train_once=mean([e["success_once"] for e in blk]),
            zero_adv_frac=mean([float(np.std([e["vs_score"] for e in g])) == 0.0 for g in full]) if full else None,
            zero_adv_frac_sparse=mean([len({e["success_once"] for e in g}) == 1 for g in full]) if full else None,
            dec_to_success=mean([e["dec"] for e in blk if e["success_once"]]),
            score_mean=mean([e["vs_score"] for e in blk]), fail_n=len(fail),
            fail_frac_vmax_gt_0p5=mean([v > 0.5 for v in fm]) if fm else None,
            fail_vmax_mean=mean(fm), fail_vmax_median=q(fm, 50), fail_vmax_p90=q(fm, 90),
            fail_vmean_mean=mean([e["vs_v"] for e in fail]),
            gap_median=q(gap, 50), gap_p10=q(gap, 10), gap_min=float(min(gap)) if gap else None))
    return rows


def heldout(ev):
    out = []
    for k in sorted({r["eval"] for r in ev}):
        rows = [r for r in ev if r["eval"] == k]
        if "vs_vmax" not in rows[0]:
            continue
        f1 = [r["vs_vmax"] for r in rows if not r["success_once"]]
        f2 = [r["vs_vmax"] for r in rows if not r["success_at_end"]]
        out.append(dict(eval=k, n=len(rows), once=mean([r["success_once"] for r in rows]),
                        end=mean([r["success_at_end"] for r in rows]),
                        fail_once_n=len(f1), fail_once_vmax_mean=mean(f1), fail_once_vmax_median=q(f1, 50),
                        fail_once_vmax_p90=q(f1, 90),
                        fail_once_frac_vmax_gt_0p5=mean([v > 0.5 for v in f1]) if f1 else None,
                        fail_once_vmean_mean=mean([r["vs_v"] for r in rows if not r["success_once"]]),
                        fail_end_n=len(f2), fail_end_vmax_mean=mean(f2), fail_end_vmax_median=q(f2, 50)))
    return out


def fail_dist(eps):
    fm = np.array([e["vs_vmax"] for e in eps if not e["success_once"]])
    if not len(fm):
        return None
    return dict(n=int(len(fm)), median=q(fm, 50), p90=q(fm, 90), frac_gt_0p5=float((fm > 0.5).mean()),
                gap_quantiles={str(p): q(1 - fm, p) for p in (0, 10, 25, 50, 75, 90)},
                hist_0_1_by_0p1=np.histogram(fm, bins=10, range=(0, 1))[0].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    a = ap.parse_args()
    rd = Path(a.run_dir)
    eps = jl(rd / "train_episodes.jsonl")
    pu = per_update(eps)
    e2 = {}
    for run in E2_RUNS:
        er = per_update_e2(jl(RUNS / run / "train_episodes.jsonl"))
        if er:
            e2[run] = {k: summ(er, k) for k in ("train_once", "zero_adv_frac_sparse", "dec_to_success")}
    keys = [k for k in (pu[0] if pu else {}) if k not in ("update", "n_groups", "fail_n")]
    n3 = len(eps) // 3
    t049 = dict(per_update=pu, summary={k: summ(pu, k) for k in keys},
                train_fail_vmax_all=fail_dist(eps),
                train_fail_vmax_first_last_third=dict(first=fail_dist(eps[:n3]), last=fail_dist(eps[-n3:])) if n3 else None,
                heldout=heldout(jl(rd / "eval_episodes.jsonl")), e2_reference=e2, definition=__doc__)
    mf = rd / "metrics.json"
    m = json.loads(mf.read_text()) if mf.exists() else {}
    m["t049"] = t049
    mf.write_text(json.dumps(m, indent=1))
    print(json.dumps(dict(summary=t049["summary"], heldout=t049["heldout"]), indent=1))


if __name__ == "__main__":
    main()
