"""T045: add CRN-GRPO diagnostics to $RUN_DIR/metrics.json["t045"] (CPU, after training).

per update: train success_once, zero-advantage group fraction (8 groups), GRPO gradient statistics at the
update's starting weights (t045_gradstats: nsr8, tr_cov, |gbar|^2; definition in that module's docstring).
E2 reference (same definitions recomputable from logs): zero-advantage fraction + train success from
train_episodes.jsonl of t022-grpo-s0, t030-grpo-s1, t030-grpo-s2. E2 gradient statistics are NOT recomputable
(no obs / u logged in those runs); stage 1 (/outputs/StochRL/t045/stage1/gradstats.json) gives the paired A vs B
gradient comparison at fixed policies instead.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from vla_residual.t045_gradstats import adv0_from_episodes, cmd_run

E2_RUNS = ["t022-grpo-s0", "t030-grpo-s1", "t030-grpo-s2"]
OUT = Path("/outputs/StochRL/runs")


def summ(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None]
    if not v:
        return None
    return dict(mean=float(np.mean(v)), first9=float(np.mean(v[:9])), last9=float(np.mean(v[-9:])), n=len(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    a = ap.parse_args()
    rd = Path(a.run_dir)
    rows = cmd_run(rd)
    flat = []
    for r in rows:
        g = r.get("grad", {})
        flat.append(dict(update=r["update"], train_once=r["train_once"], zero_adv_frac=r["zero_adv_frac"],
                         nsr8_all=g.get("all", {}).get("nsr8"), nsr8_head=g.get("head", {}).get("nsr8"),
                         tr_cov_all=g.get("all", {}).get("tr_cov"), gbar_norm2_all=g.get("all", {}).get("gbar_norm2"),
                         signal_all=g.get("all", {}).get("signal")))
    ep_rows = adv0_from_episodes(rd / "train_episodes.jsonl") if (rd / "train_episodes.jsonl").exists() else []
    e2 = {}
    for run in E2_RUNS:
        f = OUT / run / "train_episodes.jsonl"
        if f.exists():
            er = adv0_from_episodes(f)
            e2[run] = dict(zero_adv_frac=summ(er, "zero_adv_frac"), train_once=summ(er, "train_once"))
    t045 = dict(
        per_update=flat,
        summary=dict(train_once=summ(flat, "train_once"), zero_adv_frac=summ(flat, "zero_adv_frac"),
                     nsr8_all=summ(flat, "nsr8_all"), nsr8_head=summ(flat, "nsr8_head"),
                     tr_cov_all=summ(flat, "tr_cov_all"), gbar_norm2_all=summ(flat, "gbar_norm2_all")),
        from_train_episodes=dict(zero_adv_frac=summ(ep_rows, "zero_adv_frac"), train_once=summ(ep_rows, "train_once")),
        e2_reference=e2,
        definition=("zero_adv_frac: groups (8 envs, same episode id) with all-equal success_once per update. "
                    "nsr8: GRPO gradient noise share at 8 groups = (tr_cov/8)/(signal + tr_cov/8), "
                    "tr_cov = between-group trace covariance of per-group GRPO gradients g_g (ratio 1, RLinf "
                    "episode weighting), signal = |gbar|^2 - tr_cov/G; computed at the update's starting weights "
                    "approximated by the latest saved weights (save_interval 9: updates 10-18 at global_step_9, 19-27 at "
                    "global_step_18; updates 1-9 have none). See vla_residual/t045_gradstats.py."),
    )
    mf = rd / "metrics.json"
    m = json.loads(mf.read_text()) if mf.exists() else {}
    m["t045"] = t045
    mf.write_text(json.dumps(m, indent=1))
    print(json.dumps(t045["summary"], indent=1))


if __name__ == "__main__":
    main()
