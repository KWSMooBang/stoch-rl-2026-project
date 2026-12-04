"""T060 analyses (CPU).

clean  : A3 clean evaluation. Per target (base / grpo27 / ppo27): once / end on the 128 held-out seeds, paired
         difference vs base (same seed), 95% CI by paired bootstrap over seeds (10000), win / loss counts.
         Also checks the first 64 seeds of the clean base against T058 direct clean n64 (seed-wise agreement).
decomp : A2 variance decomposition (T045 analyze_t045 method). Per state (= group of 8, one train seed) and condition:
         s2 = unbiased variance of the 8 success_once outcomes. Mean s2, success, all-0 / all-1 / zero-advantage
         group fraction; components xi = A - B, eps = B - D, physics = D, xi without eps = C - D; 95% CI by
         bootstrap over states (2000, paired across conditions). D2 (D repeated) -> determinism check.
usage: python vla_residual/t060_analyze.py clean  --dir /outputs/StochRL/t060/clean
       python vla_residual/t060_analyze.py decomp --dir /outputs/StochRL/t060/decomp
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

T058_CLEAN = Path("/outputs/StochRL/t058/base/episodes_direct_clean_E50_eval0_n64_r0.jsonl")
T059_RAND_BASE = Path("/outputs/StochRL/t059/base/eval_episodes.jsonl")


def jl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def eval_by_seed(p):
    d = {}
    for r in jl(p):
        d.setdefault(int(r["seed"]), r)
    return d


def pboot(x, n=10000, seed=0):
    rng = np.random.RandomState(seed)
    m = rng.randint(0, len(x), (n, len(x)))
    b = x[m].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def clean(d):
    d = Path(d)
    tg = {p.name: eval_by_seed(p / "eval_episodes.jsonl") for p in sorted(d.iterdir())
          if (p / "eval_episodes.jsonl").exists()}
    base = tg["base"]
    seeds = sorted(base)
    out = dict(n=len(seeds), targets={})
    for name, ep in tg.items():
        assert sorted(ep) == seeds, name
        r = dict()
        for k in ("success_once", "success_at_end"):
            y = np.array([ep[s][k] for s in seeds], float)
            yb = np.array([base[s][k] for s in seeds], float)
            diff = y - yb
            r[k] = dict(rate=float(y.mean()), diff_vs_base=float(diff.mean()), ci95=pboot(diff),
                        wins=int((diff > 0).sum()), losses=int((diff < 0).sum()))
        once = np.array([ep[s]["success_once"] for s in seeds])
        end = np.array([ep[s]["success_at_end"] for s in seeds])
        r["p_end_fail_given_once"] = float((once & ~end).sum() / max(once.sum(), 1))
        out["targets"][name] = r
    if T058_CLEAN.exists():
        t58 = {int(r["seed"]): r for r in jl(T058_CLEAN)}
        com = [s for s in seeds if s in t58]
        out["t058_clean_n64"] = dict(
            n=len(com), t058_once=float(np.mean([t58[s]["once"] for s in com])),
            t060_base_once_same_seeds=float(np.mean([base[s]["success_once"] for s in com])),
            agree_once=int(sum(bool(t58[s]["once"]) == bool(base[s]["success_once"]) for s in com)),
            agree_end=int(sum(bool(t58[s]["end"]) == bool(base[s]["success_at_end"]) for s in com)))
    if T059_RAND_BASE.exists():  # clean vs DR on the same seeds (base)
        rb = eval_by_seed(T059_RAND_BASE)
        out["base_rand_t059_once"] = float(np.mean([rb[s]["success_once"] for s in seeds if s in rb]))
    (d / "clean_eval.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


CONDS = "ABCD"
DIFFS = {"xi_A-B": ("A", "B"), "eps_B-D": ("B", "D"), "physics_D": ("D", None), "xi_noeps_C-D": ("C", "D"),
         "total_A": ("A", None)}


def summarize(ps, idx):
    res = {}
    for c, dd in ps.items():
        y = dd["y"][idx]
        res[c] = dict(mean_s2=float(dd["s2"][idx].mean()), success=float(y.mean()),
                      all0=float((y.sum(1) == 0).mean()), all1=float((y.sum(1) == y.shape[1]).mean()),
                      zero_adv=float(((y.sum(1) == 0) | (y.sum(1) == y.shape[1])).mean()),
                      bernoulli_ceiling=float((y.mean(1) * (1 - y.mean(1)) * y.shape[1] / (y.shape[1] - 1)).mean()))
    for k, (a, b) in DIFFS.items():
        if a in res and (b is None or b in res):
            res[k] = res[a]["mean_s2"] - (res[b]["mean_s2"] if b else 0.0)
    if "A" in res and "B" in res:
        res["zero_adv_B-A"] = res["B"]["zero_adv"] - res["A"]["zero_adv"]
        res["xi_share_of_A"] = res["xi_A-B"] / res["A"]["mean_s2"] if res["A"]["mean_s2"] > 0 else None
    return res


def decomp(d, n_boot=2000):
    d = Path(d)
    out = {}
    for pdir in sorted(p for p in d.iterdir() if p.is_dir() and (p / "episodes.jsonl").exists()):
        states = json.loads((pdir / "meta.json").read_text())["states"]
        by = defaultdict(lambda: defaultdict(dict))  # cond -> seed -> slot -> row
        for r in jl(pdir / "episodes.jsonl"):
            by[r["cond"]][r["seed"]][r["slot"]] = r
        main = {c: by[c] for c in CONDS if c in by}
        st = [s for s in states if all(len(main[c].get(s, {})) == 8 for c in main)]
        ps = {}
        for c in main:
            y = np.array([[int(main[c][s][k]["once"]) for k in range(8)] for s in st], float)
            ps[c] = dict(y=y, s2=y.var(1, ddof=1), p=y.mean(1))
        n = len(st)
        point = summarize(ps, np.arange(n))
        rng = np.random.RandomState(0)
        boots = [summarize(ps, rng.randint(0, n, n)) for _ in range(n_boot)]
        ci = {}
        for k, v in point.items():
            if isinstance(v, dict):
                ci[k] = {kk: [float(np.percentile([b[k][kk] for b in boots], q)) for q in (2.5, 97.5)] for kk in v}
            elif v is not None:
                ci[k] = [float(np.nanpercentile([b[k] if b[k] is not None else np.nan for b in boots], q))
                         for q in (2.5, 97.5)]
        det = {}
        if "D" in by:  # within-D: all 8 members get identical inputs
            sig_same = [len({json.dumps(by["D"][s][k]["base_sig"]) for k in range(8)}) == 1 for s in st]
            det["D_within_group_identical_chunks"] = f"{sum(sig_same)}/{len(sig_same)}"
            det["D_within_group_identical_outcome"] = f"{sum(len({by['D'][s][k]['once'] for k in range(8)}) == 1 for s in st)}/{len(st)}"
        if "D2" in by and "D" in by:
            pairs = [(by["D"][s][k], by["D2"][s][k]) for s in by["D2"] for k in by["D2"][s] if k in by["D"].get(s, {})]
            det["D_vs_D2_n"] = len(pairs)
            det["D_vs_D2_outcome_agree"] = int(sum(a["once"] == b["once"] for a, b in pairs))
            det["D_vs_D2_chunk_sig_agree"] = int(sum(a["base_sig"] == b["base_sig"] for a, b in pairs))
            det["D_vs_D2_first_chunk_agree"] = int(sum(a["base_sig"][:1] == b["base_sig"][:1] for a, b in pairs))
        out[pdir.name] = dict(n_states=n, point=point, ci95=ci, determinism=det,
                              per_state={c: dict(p=ps[c]["p"].tolist(), s2=ps[c]["s2"].tolist()) for c in ps})
    (d / "decomposition.json").write_text(json.dumps(out, indent=1))
    for p, r in out.items():
        print(f"== {p} (states {r['n_states']})")
        for c in CONDS:
            if c in r["point"]:
                x, c9 = r["point"][c], r["ci95"][c]
                print(f"  {c}: s2 {x['mean_s2']:.4f} [{c9['mean_s2'][0]:.4f},{c9['mean_s2'][1]:.4f}] succ {x['success']:.3f}"
                      f" [{c9['success'][0]:.3f},{c9['success'][1]:.3f}] zero_adv {x['zero_adv']:.3f} (all0 {x['all0']:.3f}"
                      f" all1 {x['all1']:.3f}) ceiling {x['bernoulli_ceiling']:.4f}")
        for k in list(DIFFS) + ["zero_adv_B-A", "xi_share_of_A"]:
            if r["point"].get(k) is not None:
                print(f"  {k}: {r['point'][k]:+.4f} [{r['ci95'][k][0]:+.4f},{r['ci95'][k][1]:+.4f}]")
        print("  determinism:", r["determinism"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["clean", "decomp"])
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    clean(a.dir) if a.what == "clean" else decomp(a.dir)
