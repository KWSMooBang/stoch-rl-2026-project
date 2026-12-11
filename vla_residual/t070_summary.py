"""T070: RoboTwin adjust_bottle (+DR) pi0.5 residual results at update 30 (human instruction 2026-12-11: unify the
reported RoboTwin training length to 30 updates). CPU only, read-only on run dirs. L1 runs it after the T070 chain.

  CUDA_VISIBLE_DEVICES= /workspace/data0/t058/venv/bin/python -I vla_residual/t070_summary.py [--check] [--allow_missing]

Runs (each = list of run-dir pieces; a later piece overrides earlier rows of the same update / eval step)
- main GRPO s0/s1/s2 = t059-adjust_bottle-grpo-s0 / t060-grpo-s1 / t060-grpo-s2 (updates 1-27, evals 9/18/27)
  + t065-grpo-s<k>-u54 (train updates 28-30 only: the first 3 x 64 train lines of its resume-27 segment)
  + t070-pi05-grpo-s<k>-u30eval (eval of the T065 step-30 checkpoint = the update-30 eval). PPO alike (t059 ppo s0,
  t062-ppo-s1/s2, t065-ppo-*, t070-pi05-ppo-*).
- sigma (log sigma -2.5 / -0.5, seeds 0/1), alpha (x0.5 / x2, seed 0), G (4 / 16, seed 0): original run (+ failed
  first piece) + t070-<name>-u30 (train 28-30, eval 30).
- base: /outputs/StochRL/t059/base/eval_episodes.jsonl (0.492 / 0.469), same 128 held-out seeds.
Eval rows: a process that resumed from step r evaluates at r + 9 (original runs: 9/18/27); a t070 run dir holds one
128-episode eval = update 30 (train 27 -> 30, or eval-only of a step-30 checkpoint).

Statistics (10000 bootstrap replicates, numpy default_rng(--seed 0), percentile 95% CI)
- Multi-seed conditions: two-stage bootstrap as T066 (seeds resampled with replacement inside each condition, held-out
  episodes resampled ONCE per replicate and shared by all runs and the base -> pairing by episode kept).
  GRPO - PPO and sigma vs default: seeds PAIRED (same seed index drawn for both conditions), episodes shared.
- Single-seed comparisons (alpha, G): paired episode bootstrap (128 seeds).
- Signal group (T066/T067): within one update, the episodes sharing a GRPO group = G consecutive train lines
  (one initial-state seed; G=8 -> 8 groups x 8); signal if success_once is not identical within the group.
- Correlation: Pearson r between signal-group fraction over updates 1-30 and the held-out once improvement over the
  base at update 9 and 30, over the sigma/alpha GRPO runs (T066 points: log sigma -2.5 x2, -1.5 x3 (main GRPO),
  -0.5 x2, alpha x0.5, alpha x2; + the pi0 GRPO s0 run continued to 30 by T071 if --pi0_run is found -> n = 10).
Check (--check): update-27 numbers reproduce T066 (GRPO 3-seed once 0.7214, +0.2292 vs base; PPO 0.7422).
Outputs (--out /outputs/StochRL/t070): summary.json, summary_ko.md
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

RUNS = Path("/outputs/StochRL/runs")
BASE = "/outputs/StochRL/t059/base/eval_episodes.jsonl"
BASE_PI0 = "/outputs/StochRL/t063/base_rlinf/eval_episodes.jsonl"
KEYS = {"once": "success_once", "end": "success_at_end"}
NB = 10000
U = 30  # target update

ORIG_GRPO = ["t059-adjust_bottle-grpo-s0", "t060-grpo-s1", "t060-grpo-s2"]
ORIG_PPO = ["t059-adjust_bottle-ppo-s0", "t062-ppo-s1", "t062-ppo-s2"]


def main_spec(algo, s):
    o = (ORIG_GRPO if algo == "grpo" else ORIG_PPO)[s]
    return dict(name=f"{algo}-s{s}", pieces=[o], ext_train=f"t065-{algo}-s{s}-u54", u30=f"t070-pi05-{algo}-s{s}-u30eval", G=8)


def abl_spec(name, pieces, G=8):
    return dict(name=name, pieces=pieces, ext_train=None, u30=f"t070-{name}-u30", G=G)


SIGMA = {"-2.5": [abl_spec("grpo-sig25-s0", ["t060-grpo-sig25-s0"]), abl_spec("grpo-sig25-s1", ["t062-grpo-sig25-s1"])],
         "-0.5": [abl_spec("grpo-sig05-s0", ["t060-grpo-sig05-s0"]),
                  abl_spec("grpo-sig05-s1", ["t062-grpo-sig05-s1", "t062-grpo-sig05-s1-r1"])]}
ALPHA = {"x0.5": abl_spec("grpo-alpha05-s0", ["t062-grpo-alpha05-s0"]),
         "x2": abl_spec("grpo-alpha2-s0", ["t062-grpo-alpha2-s0", "t062-grpo-alpha2-s0-r1"])}
GSIZE = {"4": abl_spec("grpo-g4-s0", ["t067-grpo-g4-s0"], G=4), "16": abl_spec("grpo-g16-s0", ["t067-grpo-g16-s0"], G=16)}


def jl(p):
    p = Path(p)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def pct(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] if len(v) else None


def evals_of(run, u30=False):
    """{update: {seed: (once, end)}}; t070 run dirs (u30=True) -> their single complete eval is update 30."""
    d = RUNS / run
    by = defaultdict(dict)
    for x in jl(d / "eval_episodes.jsonl"):
        by[x.get("resume_step", 0)].setdefault(int(x["seed"]), (bool(x["success_once"]), bool(x["success_at_end"])))
    out = {}
    for rs, e in by.items():
        if len(e) < 128:
            continue
        out[U if u30 else rs + 9] = e
    return out


def train_of(run, max_update=None):
    """{update: [64 train rows]} (chunks of 64 per resume_step segment; a partial chunk is dropped)."""
    segs = defaultdict(list)
    for x in jl(RUNS / run / "train_episodes.jsonl"):
        segs[x.get("resume_step", 0)].append(x)
    out = {}
    for rs, eps in segs.items():
        for i in range(len(eps) // 64):
            u = rs + i + 1
            if max_update is None or u <= max_update:
                out[u] = eps[i * 64:(i + 1) * 64]
    return out


def load(spec, allow_missing):
    ev, tr, miss = {}, {}, []
    for p in spec["pieces"]:
        if not (RUNS / p).exists():
            miss.append(p)
            continue
        ev.update(evals_of(p))
        tr.update(train_of(p, 27))
    if spec["ext_train"]:
        t = train_of(spec["ext_train"], U)
        tr.update({u: v for u, v in t.items() if u > 27})
    if (RUNS / spec["u30"]).exists():
        e = evals_of(spec["u30"], u30=True)
        if U in e:
            ev[U] = e[U]
        if not spec["ext_train"]:
            t = train_of(spec["u30"], U)
            tr.update({u: v for u, v in t.items() if u > 27})
    for need in (9, 27, U):
        if need not in ev:
            miss.append(f"eval@{need}")
    for u in range(1, U + 1):
        if u not in tr:
            miss.append(f"train@{u}")
            break
    if miss and not allow_missing:
        raise SystemExit(f"{spec['name']}: missing {miss}")
    return dict(spec=spec, evals=ev, train=tr, missing=miss)


def base_of(path=BASE):
    b = {int(x["seed"]): (bool(x["success_once"]), bool(x["success_at_end"])) for x in jl(path)}
    assert len(b) == 128, len(b)
    return b


def mat(runs, step, seeds, j):
    return np.array([[r["evals"][step][s][j] for s in seeds] for r in runs], float)


def has(runs, step):
    return all(step in r["evals"] for r in runs)


def group_conds(conds, base, step, rng, pair=None):
    """conds: {name: [runs]} -> per condition mean / CI and diff vs base; pair=(a, b): seed-paired a - b."""
    seeds = sorted(base)
    EI = rng.integers(0, len(seeds), (NB, len(seeds)))
    nseed = {c: len(r) for c, r in conds.items()}
    SI = {c: rng.integers(0, n, (NB, n)) for c, n in nseed.items()}
    if pair:
        assert nseed[pair[0]] == nseed[pair[1]]
        SI[pair[1]] = SI[pair[0]]   # same seed index for both conditions (seed pairing)
    out = {}
    for j, k in enumerate(KEYS):
        B = np.array([base[s][j] for s in seeds], float)
        bb = B[EI].mean(1)
        boot = {}
        for c, runs in conds.items():
            M = mat(runs, step, seeds, j)                               # [n_seed, 128]
            bm = np.array([M[SI[c][b]][:, EI[b]].mean() for b in range(NB)])
            boot[c] = bm
            out.setdefault(c, {})[k] = dict(mean=round(float(M.mean()), 4), per_seed=[round(float(v), 4) for v in M.mean(1)],
                                            ci95=pct(bm), base=round(float(B.mean()), 4),
                                            diff_vs_base=round(float(M.mean() - B.mean()), 4), diff_vs_base_ci95=pct(bm - bb))
        if pair:
            a, b_ = pair
            d = boot[a] - boot[b_]
            out.setdefault(f"{a}-{b_}", {})[k] = dict(diff=round(out[a][k]["mean"] - out[b_][k]["mean"], 4), ci95=pct(d),
                                                       p_boot_le0=round(float(np.mean(d <= 0)), 4))
    return out


def paired_single(run, ref, step, base, rng):
    """single-seed run vs ref on the 128 held-out seeds: diff + paired episode bootstrap CI, base-success losses."""
    seeds = sorted(base)
    EI = rng.integers(0, len(seeds), (NB, len(seeds)))
    out = {}
    for j, k in enumerate(KEYS):
        x = np.array([run["evals"][step][s][j] for s in seeds], float)
        y = np.array([ref["evals"][step][s][j] for s in seeds], float)
        b = np.array([base[s][j] for s in seeds], float)
        d = x - y
        out[k] = dict(run=round(float(x.mean()), 4), ref=round(float(y.mean()), 4), diff=round(float(d.mean()), 4),
                      ci95=pct(d[EI].mean(1)), wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                      diff_vs_base=round(float((x - b).mean()), 4), diff_vs_base_ci95=pct((x - b)[EI].mean(1)),
                      base_success_lost=int(((b == 1) & (x == 0)).sum()), base_fail_gained=int(((b == 0) & (x == 1)).sum()),
                      ref_base_success_lost=int(((b == 1) & (y == 0)).sum()))
    return out


def train_success(run, lo=1, hi=U):
    v = [np.mean([bool(e["success_once"]) for e in run["train"][u]]) for u in range(lo, hi + 1) if u in run["train"]]
    return dict(mean=round(float(np.mean(v)), 4) if v else None, n_updates=len(v))


def signal(run, lo=1, hi=U):
    G = run["spec"]["G"]
    per, bad = {}, []
    for u in range(lo, hi + 1):
        eps = run["train"].get(u)
        if eps is None:
            continue
        blocks = [eps[i:i + G] for i in range(0, 64, G)]
        if not all(len({e["seed"] for e in bl}) == 1 for bl in blocks):
            bad.append(u)
        per[u] = float(np.mean([0 < sum(bool(e["success_once"]) for e in bl) < len(bl) for bl in blocks]))
    v = list(per.values())
    return dict(mean=round(float(np.mean(v)), 4) if v else None, n_updates=len(v), layout_fail_updates=bad,
                per_update={str(k): round(x, 4) for k, x in per.items()})


def d_once(run, step, base):
    e = run["evals"].get(step)
    if e is None:
        return None
    return float(np.mean([e[s][0] for s in base])) - float(np.mean([base[s][0] for s in base]))


def find_pi0(arg):
    if arg == "none":
        return None
    if arg:
        return arg
    c = sorted(Path(p).name for p in glob.glob(str(RUNS / "t071*pi0*grpo*s0*u30*")))
    return c[0] if c else None


def fmt(x, sign=True):
    return "–" if x is None else (f"{x:+.3f}" if sign else f"{x:.3f}")


def fci(c):
    return "–" if not c else f"[{c[0]:+.3f}, {c[1]:+.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/outputs/StochRL/t070")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--allow_missing", action="store_true", help="skip comparisons whose runs/evals are missing")
    ap.add_argument("--pi0_run", default="", help="T071 pi0 GRPO s0 run continued to 30 ('' = search t071*, 'none' = skip)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    base = base_of()
    L = lambda s: load(s, a.allow_missing)  # noqa: E731
    main_runs = {c: [L(main_spec(c, s)) for s in range(3)] for c in ("grpo", "ppo")}
    sig = {k: [L(s) for s in v] for k, v in SIGMA.items()}
    alp = {k: L(s) for k, s in ALPHA.items()}
    gsz = {k: L(s) for k, s in GSIZE.items()}
    S = dict(task="T070", note=__doc__.strip().splitlines()[0], base=BASE, n_boot=NB, rng_seed=a.seed,
             missing={r["spec"]["name"]: r["missing"] for rr in [*main_runs.values(), *sig.values(), list(alp.values()), list(gsz.values())]
                      for r in rr if r["missing"]})

    # ---- main: GRPO / PPO 3 seeds vs base, GRPO - PPO (seed-paired), at 27 (check) and 30
    S["main"] = {}
    for step in (27, U):
        runs = {c: v for c, v in main_runs.items()}
        if not all(has(v, step) for v in runs.values()):
            S["main"][str(step)] = None
            continue
        S["main"][str(step)] = group_conds({"GRPO": runs["grpo"], "PPO": runs["ppo"]}, base, step, rng, pair=("GRPO", "PPO"))
    S["main_train_once_1_30"] = {c: [train_success(r) for r in v] for c, v in main_runs.items()}
    if a.check:
        m = S["main"]["27"]
        assert abs(m["GRPO"]["once"]["mean"] - 0.7214) < 1e-3 and abs(m["GRPO"]["once"]["diff_vs_base"] - 0.2292) < 1e-3, m["GRPO"]["once"]
        assert abs(m["PPO"]["once"]["mean"] - 0.7422) < 1e-3, m["PPO"]["once"]
        S["check_27"] = dict(ok=True, grpo_once=m["GRPO"]["once"], ppo_once=m["PPO"]["once"],
                             t066_grpo_once=dict(mean=0.7214, diff=0.2292, diff_ci95=[0.1484, 0.3125]))
        print("check ok: GRPO 27 once", m["GRPO"]["once"]["mean"], m["GRPO"]["once"]["diff_vs_base"], m["GRPO"]["once"]["diff_vs_base_ci95"])

    # ---- sigma: each log sigma (2 seeds) vs default -1.5 (main GRPO s0, s1), seed-paired
    default2 = main_runs["grpo"][:2]
    S["sigma"] = {}
    for k, runs in sig.items():
        row = {}
        for step in (9, 27, U):
            if has(runs, step) and has(default2, step):
                row[str(step)] = group_conds({f"logσ {k}": runs, "logσ -1.5": default2}, base, step, rng, pair=(f"logσ {k}", "logσ -1.5"))
        row["train_once_1_30"] = [train_success(r) for r in runs]
        row["train_once_1_30_mean"] = round(float(np.mean([t["mean"] for t in row["train_once_1_30"] if t["mean"] is not None])), 4)
        row["signal_1_30"] = [signal(r)["mean"] for r in runs]
        S["sigma"][k] = row
    S["sigma_default_train_once_1_30"] = [train_success(r) for r in default2]

    # ---- alpha: x0.5, x2 vs default (main GRPO s0)
    ref = main_runs["grpo"][0]
    S["alpha"] = {}
    for k, r in alp.items():
        row = {str(step): paired_single(r, ref, step, base, rng) for step in (9, 27, U) if step in r["evals"] and step in ref["evals"]}
        row["train_once_1_30"] = train_success(r)
        row["default_train_once_1_30"] = train_success(ref)
        row["signal_1_30"] = signal(r)["mean"]
        S["alpha"][k] = row

    # ---- G: 4, 16 vs 8 (main GRPO s0) at 9 and 30; signal fraction 1-30
    S["group_size"] = {"8": dict(signal_1_30=signal(ref), train_once_1_30=train_success(ref))}
    for k, r in gsz.items():
        row = {str(step): paired_single(r, ref, step, base, rng) for step in (9, 27, U) if step in r["evals"] and step in ref["evals"]}
        row["signal_1_30"] = signal(r)
        row["train_once_1_30"] = train_success(r)
        S["group_size"][k] = row

    # ---- signal fraction vs improvement (T066 points, updates 1-30)
    pts = []
    for cond, runs in [("logσ -2.5", sig["-2.5"]), ("logσ -1.5", main_runs["grpo"]), ("logσ -0.5", sig["-0.5"]),
                       ("α×0.5", [alp["x0.5"]]), ("α×2", [alp["x2"]])]:
        for r in runs:
            pts.append(dict(cond=cond, run=r["spec"]["name"], signal_1_30=signal(r)["mean"],
                            d_once_9=d_once(r, 9, base), d_once_30=d_once(r, U, base)))
    pi0 = find_pi0(a.pi0_run)
    if pi0 and (RUNS / pi0).exists():
        bp = base_of(BASE_PI0)
        r = L(dict(name="pi0-grpo-s0", pieces=["t063-pi0-grpo-s0"], ext_train=None, u30=pi0, G=8))
        pts.append(dict(cond="π0 base", run=pi0, signal_1_30=signal(r)["mean"], d_once_9=d_once(r, 9, bp), d_once_30=d_once(r, U, bp)))
    corr = {}
    for key in ("d_once_9", "d_once_30"):
        p = [x for x in pts if x[key] is not None and x["signal_1_30"] is not None]
        corr[key] = dict(n=len(p), pearson=round(float(np.corrcoef([x["signal_1_30"] for x in p], [x[key] for x in p])[0, 1]), 4)
                         if len(p) >= 3 else None)
    S["signal_vs_improvement"] = dict(points=pts, corr=corr, pi0_run=pi0)

    json.dump(S, open(os.path.join(a.out, "summary.json"), "w"), indent=1, ensure_ascii=False,
              default=lambda o: float(o) if isinstance(o, np.floating) else int(o) if isinstance(o, np.integer) else str(o))
    write_md(S, os.path.join(a.out, "summary_ko.md"))
    print("wrote", a.out)


def write_md(S, path):
    L = ["# T070 RoboTwin adjust_bottle π0.5, 업데이트 30 요약", "",
         f"base(held-out 128): {S['base']}. 95% CI = bootstrap {S['n_boot']}회 (다중 seed: 2단계 seed→episode, episode 공유).", ""]
    if S.get("missing"):
        L += ["**누락**: " + "; ".join(f"{k}: {v}" for k, v in S["missing"].items()), ""]
    L += ["## 주 run (GRPO·PPO 3 seed)", "", "| 업데이트 | 조건 | once | Δonce vs base [CI] | end | Δend vs base [CI] |", "|---|---|---|---|---|---|"]
    for step, m in S["main"].items():
        if not m:
            L.append(f"| {step} | – | 누락 | | | |")
            continue
        for c in ("GRPO", "PPO"):
            o, e = m[c]["once"], m[c]["end"]
            L.append(f"| {step} | {c} | {fmt(o['mean'], False)} | {fmt(o['diff_vs_base'])} {fci(o['diff_vs_base_ci95'])} | "
                     f"{fmt(e['mean'], False)} | {fmt(e['diff_vs_base'])} {fci(e['diff_vs_base_ci95'])} |")
        g = m["GRPO-PPO"]
        L.append(f"| {step} | GRPO−PPO (seed 짝) | {fmt(g['once']['diff'])} {fci(g['once']['ci95'])} | | {fmt(g['end']['diff'])} {fci(g['end']['ci95'])} | |")
    L += ["", "## σ (log σ, seed 0·1) vs 기본 −1.5 (GRPO s0·s1)", "",
          "| log σ | 업데이트 | once | 차이 vs 기본 [CI] | end | 차이 [CI] | 학습 중 once(1–30) | 신호 그룹(1–30) |", "|---|---|---|---|---|---|---|---|"]
    for k, row in S["sigma"].items():
        for step in ("9", "27", str(U)):
            if step not in row:
                continue
            m = row[step]
            c, d = f"logσ {k}", f"logσ {k}-logσ -1.5"
            L.append(f"| {k} | {step} | {fmt(m[c]['once']['mean'], False)} | {fmt(m[d]['once']['diff'])} {fci(m[d]['once']['ci95'])} | "
                     f"{fmt(m[c]['end']['mean'], False)} | {fmt(m[d]['end']['diff'])} {fci(m[d]['end']['ci95'])} | "
                     f"{fmt(row['train_once_1_30_mean'], False)} | {', '.join(fmt(x, False) for x in row['signal_1_30'])} |")
    dt = [t["mean"] for t in S["sigma_default_train_once_1_30"] if t["mean"] is not None]
    if dt:
        L.append(f"\n기본(−1.5) s0·s1 학습 중 once(1–30) 평균 {np.mean(dt):.3f}.")
    L += ["", "## α (seed 0) vs 기본 ×1 (GRPO s0)", "",
          "| α | 업데이트 | once | 차이 [CI] | end | 차이 [CI] | base 성공→실패 (once/end) | 기본의 같은 수 |", "|---|---|---|---|---|---|---|---|"]
    for k, row in S["alpha"].items():
        for step in ("9", "27", str(U)):
            if step not in row:
                continue
            o, e = row[step]["once"], row[step]["end"]
            L.append(f"| {k} | {step} | {fmt(o['run'], False)} | {fmt(o['diff'])} {fci(o['ci95'])} | {fmt(e['run'], False)} | "
                     f"{fmt(e['diff'])} {fci(e['ci95'])} | {o['base_success_lost']}/{e['base_success_lost']} | "
                     f"{o['ref_base_success_lost']}/{e['ref_base_success_lost']} |")
        L.append(f"| {k} | 학습 중 once(1–30) | {fmt(row['train_once_1_30']['mean'], False)} (기본 {fmt(row['default_train_once_1_30']['mean'], False)}) | | | | | |")
    L += ["", "## GRPO 그룹 크기 G (seed 0) vs G=8 (GRPO s0)", "",
          "| G | 업데이트 | once | 차이 [CI] | end | 차이 [CI] | 신호 그룹(1–30) | 학습 중 once(1–30) |", "|---|---|---|---|---|---|---|---|"]
    g8 = S["group_size"]["8"]
    L.append(f"| 8 | – | | | | | {fmt(g8['signal_1_30']['mean'], False)} | {fmt(g8['train_once_1_30']['mean'], False)} |")
    for k in ("4", "16"):
        row = S["group_size"][k]
        for step in ("9", str(U)):
            if step not in row:
                continue
            o, e = row[step]["once"], row[step]["end"]
            L.append(f"| {k} | {step} | {fmt(o['run'], False)} | {fmt(o['diff'])} {fci(o['ci95'])} | {fmt(e['run'], False)} | "
                     f"{fmt(e['diff'])} {fci(e['ci95'])} | {fmt(row['signal_1_30']['mean'], False)} | {fmt(row['train_once_1_30']['mean'], False)} |")
    sv = S["signal_vs_improvement"]
    L += ["", "## 신호 그룹 비율(1–30) vs held-out once 개선", "",
          f"Pearson r: 업데이트 9 = {sv['corr']['d_once_9']['pearson']} (n={sv['corr']['d_once_9']['n']}), "
          f"업데이트 30 = {sv['corr']['d_once_30']['pearson']} (n={sv['corr']['d_once_30']['n']}); π0 run: {sv['pi0_run'] or '없음'}", "",
          "| 조건 | run | 신호(1–30) | Δonce@9 | Δonce@30 |", "|---|---|---|---|---|"]
    for p in sv["points"]:
        L.append(f"| {p['cond']} | {p['run']} | {fmt(p['signal_1_30'], False)} | {fmt(p['d_once_9'])} | {fmt(p['d_once_30'])} |")
    if S.get("check_27"):
        c = S["check_27"]
        L += ["", f"재현 확인(업데이트 27): GRPO once {c['grpo_once']['mean']:.4f}, Δ {c['grpo_once']['diff_vs_base']:+.4f} "
              f"{fci(c['grpo_once']['diff_vs_base_ci95'])} (T066: 0.7214, +0.2292 [+0.148, +0.313]); PPO once {c['ppo_once']['mean']:.4f} (T066 0.7422)."]
    Path(path).write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
