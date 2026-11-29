"""T045 stage-1 analysis: within-group outcome variance per condition and its decomposition (CPU).

Per state (= group of 8 envs, same episode id) and condition: s2 = unbiased variance of the 8 success_once outcomes
(the GRPO reward). Reported per condition: mean s2, success rate, all-0 / all-1 / zero-advantage group fraction.
Decomposition (paired over the same states): base luck ~ A - B, residual exploration ~ B - D, physics/numeric ~ D,
base luck without residual noise ~ C - D. 95% CI: bootstrap over states (2000 resamples, paired across conditions).
usage: python -m vla_residual.analyze_t045 --dir /outputs/StochRL/t045/stage1
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CONDS = "ABCD"
DIFFS = {"base_A-B": ("A", "B"), "residual_B-D": ("B", "D"), "physics_D": ("D", None), "base_nores_C-D": ("C", "D"),
         "total_A": ("A", None)}


def load(pdir):
    by = defaultdict(lambda: defaultdict(list))  # cond -> eid -> outcomes
    for l in open(pdir / "episodes.jsonl"):
        r = json.loads(l)
        by[r["cond"]][r["eid"]].append(int(r["once"]))
    return by


def per_state(by, eids):
    out = {}
    for c in by:
        y = np.array([by[c][e] for e in eids], float)  # (n_states, 8)
        out[c] = dict(y=y, s2=y.var(1, ddof=1), p=y.mean(1))
    return out


def summarize(ps, idx):
    res = {}
    for c, d in ps.items():
        y = d["y"][idx]
        res[c] = dict(mean_s2=float(d["s2"][idx].mean()), success=float(y.mean()),
                      all0=float((y.sum(1) == 0).mean()), all1=float((y.sum(1) == y.shape[1]).mean()),
                      zero_adv=float(((y.sum(1) == 0) | (y.sum(1) == y.shape[1])).mean()))
    for k, (a, b) in DIFFS.items():
        if a in res and (b is None or b in res):
            res[k] = res[a]["mean_s2"] - (res[b]["mean_s2"] if b else 0.0)
    if "A" in res and "B" in res:
        res["zero_adv_B-A"] = res["B"]["zero_adv"] - res["A"]["zero_adv"]
        res["base_share_of_A"] = res["base_A-B"] / res["A"]["mean_s2"] if res["A"]["mean_s2"] > 0 else None
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args()
    d = Path(a.dir)
    out = {}
    for pdir in sorted(p for p in d.iterdir() if p.is_dir() and (p / "episodes.jsonl").exists()):
        eids = json.loads((pdir / "meta.json").read_text())["eids"]
        by = load(pdir)
        eids = [e for e in eids if all(len(by[c][e]) == 8 for c in by)]
        ps = per_state(by, eids)
        n = len(eids)
        point = summarize(ps, np.arange(n))
        rng = np.random.RandomState(0)
        boots = [summarize(ps, rng.randint(0, n, n)) for _ in range(a.n_boot)]
        ci = {}
        for k, v in point.items():
            if isinstance(v, dict):
                ci[k] = {kk: [float(np.percentile([b[k][kk] for b in boots], q)) for q in (2.5, 97.5)] for kk in v}
            elif v is not None:
                ci[k] = [float(np.nanpercentile([b[k] if b[k] is not None else np.nan for b in boots], q))
                         for q in (2.5, 97.5)]
        out[pdir.name] = dict(n_states=n, point=point, ci95=ci,
                              per_state={c: dict(p=ps[c]["p"].tolist(), s2=ps[c]["s2"].tolist()) for c in ps})
    (d / "decomposition.json").write_text(json.dumps(out, indent=1))
    for p, r in out.items():
        print(f"== {p} (states {r['n_states']})")
        for c in CONDS:
            if c in r["point"]:
                x, ci = r["point"][c], r["ci95"][c]
                print(f"  {c}: s2 {x['mean_s2']:.4f} [{ci['mean_s2'][0]:.4f},{ci['mean_s2'][1]:.4f}]  succ "
                      f"{x['success']:.3f}  zero_adv {x['zero_adv']:.3f} (all0 {x['all0']:.3f} all1 {x['all1']:.3f})")
        for k in DIFFS:
            if k in r["point"]:
                print(f"  {k}: {r['point'][k]:+.4f} [{r['ci95'][k][0]:+.4f},{r['ci95'][k][1]:+.4f}]")
        for k in ("zero_adv_B-A", "base_share_of_A"):
            if r["point"].get(k) is not None:
                print(f"  {k}: {r['point'][k]:+.3f} [{r['ci95'][k][0]:+.3f},{r['ci95'][k][1]:+.3f}]")


if __name__ == "__main__":
    main()
