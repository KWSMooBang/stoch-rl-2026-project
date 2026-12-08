"""T069: pi0 RoboTwin adjust_bottle (+DR) - GRPO vs PPO over 3 seeds, each vs the pi0 base, paired on the same 128
held-out seeds (same pi0 noise per (seed, decision) as the base evaluation).

Inputs: run dirs /outputs/StochRL/runs/<id> (GRPO s0 = t063-pi0-grpo-s0, s1/s2 = t069-pi0-grpo-s*, PPO = t069-pi0-ppo-s*),
base /outputs/StochRL/t063/base_rlinf/eval_episodes.jsonl (0.609 / 0.609).

Process pieces: a run dir may hold several processes (segments of 9 updates; after a crash, an attempt resumes from
the newest checkpoint and replays updates). Rows are assigned to the process that wrote them by their wall time and the
segment start times in segments.txt; per process, train rows are chunks of 64 episodes = updates S+1, S+2, ... and the
eval of a process resumed from S is at step 9 * (S // 9 + 1) (min 27). Later processes override earlier ones.

Outputs (--out, default /outputs/StochRL/t069): summary.json, summary_ko.md
  - per run and eval step (9/18/27): success_once / success_at_end, paired difference vs base with a 95% CI (bootstrap
    over seeds, 10000, numpy default_rng(0) per run, steps in order, once then end = t063_paired.py), wins / losses,
    exact McNemar p
  - per algorithm (3 seeds): mean success and mean difference vs base with a two-stage bootstrap CI (seeds with
    replacement, then episodes with replacement within each drawn seed, paired with the base on the episode)
  - GRPO - PPO with seeds paired (s0-s0, s1-s1, s2-s2), two-stage bootstrap on the per-episode differences
  - training success (once) per update, per run and per-algorithm mean
  - GRPO groups with signal: fraction of the 8 groups per update (8 consecutive train lines, one seed) with
    0 < successes < 8, per run (mean over updates, and per update)
  - GPU-h per run (results.tsv row; else metrics.json gpu_h_all_pieces)
Check: --check reproduces T063's t063-pi0-grpo-s0 numbers (step 27: 0.750 / 0.750, once +0.1406 [+0.0781, +0.2109] =
t063_paired.py; EXPERIMENTS.md writes the CI rounded as [+0.07, +0.21]).
usage: python vla_residual/t069_summary.py [--check] [--allow_missing]
"""
import argparse
import json
import re
from collections import defaultdict
from datetime import datetime
from math import comb
from pathlib import Path

import numpy as np

RUNS = Path("/outputs/StochRL/runs")
BASE = "/outputs/StochRL/t063/base_rlinf/eval_episodes.jsonl"
GRPO = ["t063-pi0-grpo-s0", "t069-pi0-grpo-s1", "t069-pi0-grpo-s2"]
PPO = ["t069-pi0-ppo-s0", "t069-pi0-ppo-s1", "t069-pi0-ppo-s2"]
SEG, TOTAL, STEPS = 9, 27, (9, 18, 27)
METRICS = ("success_once", "success_at_end")
NB = 10000


def rows(p):
    p = Path(p)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def seg_starts(run_dir):
    """[(t_start epoch, resume_step)] from segments.txt in file order (each attempt restarts the segment count)."""
    out = []
    f = Path(run_dir) / "segments.txt"
    for ln in (f.read_text().splitlines() if f.exists() else []):
        m = re.search(r"segment \d+: resume_step=(\d+) -> max_epochs=\d+ \((\S+)\)", ln)
        if m:
            out.append((datetime.fromisoformat(m.group(2)).timestamp(), int(m.group(1))))
    return out


def split_pieces(run_dir, fname):
    """rows of <fname> grouped by writing process: list of (resume_step, rows) in time order."""
    rr = rows(Path(run_dir) / fname)
    st = seg_starts(run_dir)
    if not st:
        st = [(-1.0, 0)]
    groups = [[] for _ in st]
    starts = np.array([s for s, _ in st])
    for r in rr:
        i = max(0, int(np.searchsorted(starts, r.get("wall", 0.0), side="right")) - 1)
        if st[i][1] != r.get("resume_step", 0):   # wall clock and segment log disagree: trust resume_step
            cand = [j for j, (_, s) in enumerate(st) if s == r.get("resume_step", 0) and st[j][0] <= r.get("wall", 0)]
            i = cand[-1] if cand else i
        groups[i].append(r)
    return [(st[i][1], g) for i, g in enumerate(groups) if g]


def load_run(run_id):
    d = RUNS / run_id
    evals, train = {}, {}
    for rs, rr in split_pieces(d, "eval_episodes.jsonl"):
        ev = defaultdict(dict)
        for r in rr:
            ev[r["eval"]].setdefault(r["seed"], r)
        for k in sorted(ev):
            if len(ev[k]) >= 128:
                evals[min(TOTAL, SEG * (rs // SEG + 1))] = ev[k]
    for rs, rr in split_pieces(d, "train_episodes.jsonl"):
        for i in range(len(rr) // 64):
            train[rs + i + 1] = rr[i * 64:(i + 1) * 64]
    return dict(id=run_id, evals=evals, train=train, dir=d)


def mcnemar(w, l):
    n = w + l
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n)


def q(v):
    return [round(float(np.quantile(v, 0.025)), 4), round(float(np.quantile(v, 0.975)), 4)]


def paired_vs_base(run, base):
    """= t063_paired.py (fresh default_rng(0) per run, steps in order, once then end)."""
    rng = np.random.default_rng(0)
    out = {}
    for step in sorted(run["evals"]):
        e = run["evals"][step]
        seeds = sorted(set(e) & set(base))
        row = dict(n=len(seeds))
        for m in METRICS:
            x = np.array([e[s][m] for s in seeds], float)
            b = np.array([base[s][m] for s in seeds], float)
            dlt = x - b
            bs = dlt[rng.integers(0, len(dlt), (NB, len(dlt)))].mean(1)
            w, l = int((dlt > 0).sum()), int((dlt < 0).sum())
            row[m] = dict(run=round(x.mean(), 4), base=round(b.mean(), 4), diff=round(dlt.mean(), 4), ci95=q(bs),
                          wins=w, losses=l, mcnemar_p=round(mcnemar(w, l), 4))
        out[step] = row
    return out


def two_stage(mats, rng):
    """mats: [n_seed, n_ep] per-episode values (differences or successes) -> mean and 2-stage bootstrap CI."""
    M = np.asarray(mats, float)
    S, E = M.shape
    si = rng.integers(0, S, (NB, S))
    ei = rng.integers(0, E, (NB, S, E))
    bs = M[si[:, :, None], ei].mean(axis=(1, 2))
    return dict(mean=round(float(M.mean()), 4), ci95=q(bs), per_seed=[round(float(v), 4) for v in M.mean(1)])


def ep_matrix(runs, step, m, base=None, other=None):
    """[n_run, 128] of run success (minus base, or minus the paired run in `other`) on the common seeds."""
    seeds = sorted(set(base) if base is not None else set(runs[0]["evals"][step]))
    for r in runs + (other or []):
        seeds = sorted(set(seeds) & set(r["evals"][step]))
    out = []
    for i, r in enumerate(runs):
        x = np.array([r["evals"][step][s][m] for s in seeds], float)
        if other is not None:
            x = x - np.array([other[i]["evals"][step][s][m] for s in seeds], float)
        elif base is not None:
            x = x - np.array([base[s][m] for s in seeds], float)
        out.append(x)
    return np.array(out), len(seeds)


def informative(run):
    per = {}
    for u, eps in sorted(run["train"].items()):
        blocks = [eps[b * 8:(b + 1) * 8] for b in range(8)]
        if not all(len({e["seed"] for e in bl}) == 1 for bl in blocks):
            per[u] = None   # layout check failed (should not happen: 8 consecutive lines share one seed)
            continue
        per[u] = float(np.mean([0 < sum(bool(e["success_once"]) for e in bl) < 8 for bl in blocks]))
    v = [x for x in per.values() if x is not None]
    return dict(mean=round(float(np.mean(v)), 4) if v else None, per_update=per,
                layout_fail=[u for u, x in per.items() if x is None])


def gpu_h(run_id):
    tsv = Path("/outputs/StochRL/results.tsv")
    h = None
    if tsv.exists():
        for ln in tsv.read_text().splitlines():
            f = ln.split("\t")
            if f and f[0] == run_id and len(f) > 4:
                try:
                    h = float(f[4])
                except ValueError:
                    pass
    if h is None:
        mj = RUNS / run_id / "metrics.json"
        if mj.exists():
            h = json.loads(mj.read_text()).get("gpu_h_all_pieces")
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grpo", nargs="+", default=GRPO)
    ap.add_argument("--ppo", nargs="+", default=PPO)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", default="/outputs/StochRL/t069")
    ap.add_argument("--check", action="store_true", help="assert the t063-pi0-grpo-s0 reproduction")
    ap.add_argument("--allow_missing", action="store_true", help="skip runs without all 3 evaluations")
    a = ap.parse_args()
    base = {r["seed"]: r for r in rows(a.base)}
    assert len(base) == 128, len(base)
    algos = {}
    for name, ids in (("grpo", a.grpo), ("ppo", a.ppo)):
        rs = []
        for i in ids:
            r = load_run(i)
            if not all(s in r["evals"] for s in STEPS):
                msg = f"{i}: evals at {sorted(r['evals'])}, need {STEPS}"
                if not a.allow_missing:
                    raise SystemExit(msg)
                print("[t069] skip", msg)
                continue
            rs.append(r)
        algos[name] = rs

    out = dict(base=dict(path=a.base, **{m: round(float(np.mean([r[m] for r in base.values()])), 4) for m in METRICS}),
               runs={}, algo={}, grpo_minus_ppo={})
    for name, rs in algos.items():
        for r in rs:
            tr = {u: round(float(np.mean([e["success_once"] for e in eps])), 4) for u, eps in sorted(r["train"].items())}
            out["runs"][r["id"]] = dict(algo=name, vs_base=paired_vs_base(r, base), train_once=tr,
                                        train_once_mean=round(float(np.mean(list(tr.values()))), 4) if tr else None,
                                        informative=informative(r) if name == "grpo" else None, gpu_h=gpu_h(r["id"]))
    rng = np.random.default_rng(1)
    for name, rs in algos.items():
        if not rs:
            continue
        res = dict(runs=[r["id"] for r in rs])
        for step in STEPS:
            res[step] = {}
            for m in METRICS:
                d, n = ep_matrix(rs, step, m, base=base)
                x, _ = ep_matrix(rs, step, m)
                res[step][m] = dict(n_ep=n, success=two_stage(x, rng), diff_vs_base=two_stage(d, rng))
        ups = sorted(set.intersection(*[set(r["train"]) for r in rs]))
        res["train_once_mean"] = {u: round(float(np.mean([np.mean([e["success_once"] for e in r["train"][u]])
                                                          for r in rs])), 4) for u in ups}
        if name == "grpo":
            inf = [out["runs"][r["id"]]["informative"]["mean"] for r in rs]
            res["informative_mean"] = round(float(np.mean([v for v in inf if v is not None])), 4)
        hs = [out["runs"][r["id"]]["gpu_h"] for r in rs]
        res["gpu_h"] = dict(per_run=hs, mean=round(float(np.mean([h for h in hs if h is not None])), 3)
                            if any(h is not None for h in hs) else None)
        out["algo"][name] = res

    # GRPO - PPO, seeds paired by seed index (s0-s0, s1-s1, s2-s2)
    sd = lambda rid: int(re.search(r"-s(\d+)$", rid).group(1))
    G = {sd(r["id"]): r for r in algos["grpo"]}
    P = {sd(r["id"]): r for r in algos["ppo"]}
    common = sorted(set(G) & set(P))
    if common:
        gm = dict(pairs=[[G[s]["id"], P[s]["id"]] for s in common])
        for step in STEPS:
            gm[step] = {}
            for m in METRICS:
                d, n = ep_matrix([G[s] for s in common], step, m, other=[P[s] for s in common])
                gm[step][m] = dict(n_ep=n, **two_stage(d, rng))
        out["grpo_minus_ppo"] = gm

    if a.check:
        c = out["runs"]["t063-pi0-grpo-s0"]["vs_base"][27]
        got = (c["success_once"]["run"], c["success_at_end"]["run"], c["success_once"]["diff"], c["success_once"]["ci95"])
        print("[t069] check t063-pi0-grpo-s0 step 27:", got)
        assert abs(got[0] - 0.75) < 1e-9 and abs(got[1] - 0.75) < 1e-9, got
        # t063_paired.py gives +0.1406 [+0.0781, +0.2109]; EXPERIMENTS.md rounds the CI to [+0.07, +0.21]
        assert got[2] == 0.1406 and got[3] == [0.0781, 0.2109], got
        out["check_t063_s0"] = dict(step27=got, ok=True)

    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    js = json.dumps(out, indent=1, default=lambda o: o if not isinstance(o, np.generic) else o.item())
    (od / "summary.json").write_text(js)
    (od / "summary_ko.md").write_text(report_ko(out))
    print(report_ko(out))


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def ci(c):
    return f"[{c[0]:+.3f}, {c[1]:+.3f}]"


def report_ko(o):
    L = ["# T069 π0 RoboTwin adjust_bottle(+DR): GRPO vs PPO 3 seed", "",
         f"base (π0, held-out 128): once {o['base']['success_once']:.3f} / end {o['base']['success_at_end']:.3f}"
         f" (`{o['base']['path']}`)", "",
         "## run별 held-out 성공률 (once / end)과 base 대비 짝지은 차이 (seed bootstrap 95% CI, McNemar p)", "",
         "| run | step | once | end | Δonce [CI] | Δend [CI] | W/L (once) | p (once) |", "|---|---|---|---|---|---|---|---|"]
    for rid, r in o["runs"].items():
        for st, v in sorted(r["vs_base"].items(), key=lambda kv: int(kv[0])):
            so, se = v["success_once"], v["success_at_end"]
            L.append(f"| {rid} | {st} | {so['run']:.3f} | {se['run']:.3f} | {so['diff']:+.3f} {ci(so['ci95'])} | "
                     f"{se['diff']:+.3f} {ci(se['ci95'])} | {so['wins']}/{so['losses']} | {so['mcnemar_p']:.3g} |")
    L += ["", "## 3 seed 평균 (2단계 bootstrap: seed → episode)", "",
          "| algo | step | once | Δonce vs base [CI] | end | Δend vs base [CI] |", "|---|---|---|---|---|---|"]
    for name, a in o["algo"].items():
        for st in STEPS:
            v = a[st]
            L.append(f"| {name} (n={len(a['runs'])}) | {st} | {v['success_once']['success']['mean']:.3f} {ci(v['success_once']['success']['ci95'])} | "
                     f"{v['success_once']['diff_vs_base']['mean']:+.3f} {ci(v['success_once']['diff_vs_base']['ci95'])} | "
                     f"{v['success_at_end']['success']['mean']:.3f} | "
                     f"{v['success_at_end']['diff_vs_base']['mean']:+.3f} {ci(v['success_at_end']['diff_vs_base']['ci95'])} |")
    gm = o.get("grpo_minus_ppo") or {}
    if gm:
        L += ["", f"## GRPO − PPO (같은 seed끼리 짝지음: {', '.join('/'.join(p) for p in gm['pairs'])}; 2단계 bootstrap)", "",
              "| step | Δonce [CI] | seed별 | Δend [CI] | seed별 |", "|---|---|---|---|---|"]
        for st in STEPS:
            v = gm[st]
            L.append(f"| {st} | {v['success_once']['mean']:+.3f} {ci(v['success_once']['ci95'])} | "
                     f"{', '.join(f'{x:+.3f}' for x in v['success_once']['per_seed'])} | "
                     f"{v['success_at_end']['mean']:+.3f} {ci(v['success_at_end']['ci95'])} | "
                     f"{', '.join(f'{x:+.3f}' for x in v['success_at_end']['per_seed'])} |")
    L += ["", "## 학습 중 성공률 (train once, 64 episode/업데이트)과 비용", "",
          "| run | 평균 | 1–9 | 10–18 | 19–27 | GRPO 신호 그룹 비율 | GPU-h |", "|---|---|---|---|---|---|---|"]
    for rid, r in o["runs"].items():
        t = {int(k): v for k, v in r["train_once"].items()}
        blk = [np.mean([t[u] for u in range(lo, lo + 9) if u in t]) if any(u in t for u in range(lo, lo + 9)) else None
               for lo in (1, 10, 19)]
        inf = r["informative"]["mean"] if r["informative"] else None
        L.append(f"| {rid} | {f3(r['train_once_mean'])} | {' | '.join(f3(b) for b in blk)} | {f3(inf)} | {f3(r['gpu_h'])} |")
    for name, a in o["algo"].items():
        L.append(f"\n{name}: 평균 GPU-h/run {f3(a['gpu_h']['mean'])}" +
                 (f", 신호 있는 그룹 비율 평균 {f3(a.get('informative_mean'))}" if name == "grpo" else ""))
    if "check_t063_s0" in o:
        L += ["", f"검증: t063-pi0-grpo-s0 step 27 재현 {o['check_t063_s0']['step27']} (T063 t063_paired.py: 0.750/0.750, +0.1406 [+0.0781, +0.2109])"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
