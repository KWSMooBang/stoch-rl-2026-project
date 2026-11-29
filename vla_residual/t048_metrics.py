"""T048: add V_hat-score GRPO diagnostics to $RUN_DIR/metrics.json["t048"] (CPU, after training).

Per update (64 train episodes = 8 groups of 8 with the same eid; train_episodes.jsonl rows carry vs_p / vs_v / vs_score):
  train_once, zero_adv_frac (all-equal GRPO score in a group; score = vs_score), zero_adv_frac_sparse (all-equal
  success_once = what E2 would have had), hacking indicators on FAILED episodes: frac with mean p > 0.5 and mean p
  (p = V_hat_end of the decision states; failures have no p = 1 tail), decisions to success of successful episodes.
Held-out evaluation (eval_episodes.jsonl, 128 ids, 16 decisions, no terminations): per evaluation, mean V_hat_end over
  the 16 decision states of failed episodes (success_once false; and success_at_end false), frac with mean V > 0.5.
E2 reference (same definitions from logs): train_once, zero_adv_frac_sparse, decisions to success for
  t022-grpo-s0 / t030-grpo-s1 / t030-grpo-s2.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

E2_RUNS = ["t022-grpo-s0", "t030-grpo-s1", "t030-grpo-s2"]
RUNS = Path("/outputs/StochRL/runs")
GS, PER_UPDATE = 8, 64


def jl(p):
    p = Path(p)
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def mean(x):
    x = [v for v in x if v is not None]
    return float(np.mean(x)) if x else None


def slope(y):
    y = np.asarray([v for v in y if v is not None], float)
    if len(y) < 3:
        return None
    x = np.arange(len(y), dtype=float)
    return float(np.polyfit(x, y, 1)[0])


def per_update(eps):
    rows = []
    for k in range(len(eps) // PER_UPDATE):
        blk = eps[k * PER_UPDATE:(k + 1) * PER_UPDATE]
        groups = {}
        for e in blk:
            groups.setdefault(e["eid"], []).append(e)
        full = [g for g in groups.values() if len(g) == GS]
        r = dict(update=k + 1, train_once=mean([e["success_once"] for e in blk]),
                 zero_adv_frac_sparse=mean([len({e["success_once"] for e in g}) == 1 for g in full]) if full else None,
                 dec_to_success=mean([e["dec"] for e in blk if e["success_once"]]), n_groups=len(full))
        if "vs_score" in blk[0]:
            fail = [e for e in blk if not e["success_once"]]
            r.update(zero_adv_frac=mean([float(np.std([e["vs_score"] for e in g])) == 0.0 for g in full]) if full else None,
                     score_mean=mean([e["vs_score"] for e in blk]),
                     fail_n=len(fail), fail_p_mean=mean([e["vs_p"] for e in fail]),
                     fail_frac_p_gt_0p5=mean([e["vs_p"] > 0.5 for e in fail]) if fail else None,
                     succ_vpre_mean=mean([e["vs_v"] for e in blk if e["success_once"]]))
        rows.append(r)
    return rows


def summ(rows, key):
    v = [r.get(key) for r in rows if r.get(key) is not None]
    if not v:
        return None
    return dict(mean=float(np.mean(v)), first9=float(np.mean(v[:9])), last9=float(np.mean(v[-9:])),
                slope_per_update=slope(v), n=len(v))


def heldout(ev):
    out = []
    for k in sorted({r["eval"] for r in ev}):
        rows = [r for r in ev if r["eval"] == k]
        if "vs_v" not in rows[0]:
            continue
        f1 = [r for r in rows if not r["success_once"]]
        f2 = [r for r in rows if not r["success_at_end"]]
        out.append(dict(eval=k, n=len(rows), once=mean([r["success_once"] for r in rows]),
                        end=mean([r["success_at_end"] for r in rows]),
                        fail_once_n=len(f1), fail_once_vhat_mean=mean([r["vs_v"] for r in f1]),
                        fail_once_frac_vhat_gt_0p5=mean([r["vs_v"] > 0.5 for r in f1]) if f1 else None,
                        fail_end_n=len(f2), fail_end_vhat_mean=mean([r["vs_v"] for r in f2]),
                        succ_once_p_mean=mean([r["vs_p"] for r in rows if r["success_once"]])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    a = ap.parse_args()
    rd = Path(a.run_dir)
    pu = per_update(jl(rd / "train_episodes.jsonl"))
    e2 = {}
    for run in E2_RUNS:
        er = per_update(jl(RUNS / run / "train_episodes.jsonl"))
        if er:
            e2[run] = {k: summ(er, k) for k in ("train_once", "zero_adv_frac_sparse", "dec_to_success")}
    t048 = dict(
        per_update=pu,
        summary={k: summ(pu, k) for k in ("train_once", "zero_adv_frac", "zero_adv_frac_sparse", "dec_to_success",
                                          "score_mean", "fail_p_mean", "fail_frac_p_gt_0p5", "succ_vpre_mean")},
        heldout=heldout(jl(rd / "eval_episodes.jsonl")),
        e2_reference=e2,
        definition=__doc__,
    )
    mf = rd / "metrics.json"
    m = json.loads(mf.read_text()) if mf.exists() else {}
    m["t048"] = t048
    mf.write_text(json.dumps(m, indent=1))
    print(json.dumps(dict(summary=t048["summary"], heldout=t048["heldout"]), indent=1))


if __name__ == "__main__":
    main()
