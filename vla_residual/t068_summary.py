"""T068 paired summary: OFT place_container_plate GRPO residual, seeds 0 / 1 / 2 vs the OFT base (held-out 128).

Inputs
  runs  : /outputs/StochRL/runs/<base id>[-rN...] pieces (crash -> resume from checkpoint), default
          t061-place_container_plate-grpo-s0 (seed 0, T061), t068-oft-pcp-grpo-s1, t068-oft-pcp-grpo-s2.
  base  : /outputs/StochRL/t061/base/episodes_pcp_direct.jsonl (one row per held-out seed: seed, once, end).
Eval rows (eval_episodes.jsonl) carry resume_step; an eval in a process resumed from step S is at step
9 * (S // 9 + 1) (min 27) (t059_metrics.py rule, also valid for run_t061b / run_t068 3-update segments because
t061_train.py evaluates only at 9 / 18 / 27). Per step the last complete (128 seeds) evaluation over the pieces
(ordered by t_start) is kept. Train rows: per piece and resume_step, chunks of 64 = updates S+1, S+2, ...; a later piece
overwrites an update (crashed pieces' partial chunks dropped). A GRPO group = the 8 episodes of one update on one seed
(4 consecutive rollout epochs x 2 envs); "signal" = the group's sparse outcomes (success_once) are not all equal.

Statistics (fixed RNG, B resamples, percentile 95% CI)
  per seed / step : once, end; paired difference vs base on the same 128 seeds, episode bootstrap CI.
  3-seed mean     : mean over seeds of the paired difference; CI by two-stage bootstrap (seeds with replacement, then
                    episodes with replacement; one episode draw shared by all drawn seeds since every run is evaluated
                    on the same 128 held-out scenes). Also: nested variant (independent episode draws per seed;
                    narrower, understates scene variance) and an episode-level CI with the seed set fixed.
-> <out>/summary.json, <out>/summary_ko.md
usage: python vla_residual/t068_summary.py [--runs a b c] [--out /outputs/StochRL/t068] [--B 10000]
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

RUNS = "/outputs/StochRL/runs"
BASE = "/outputs/StochRL/t061/base/episodes_pcp_direct.jsonl"
DEFAULT_RUNS = ["t061-place_container_plate-grpo-s0", "t068-oft-pcp-grpo-s1", "t068-oft-pcp-grpo-s2"]
SEG, TOTAL, STEPS, NEVAL, NTRAIN, G = 9, 27, (9, 18, 27), 128, 64, 8


def rows(p):
    p = Path(p)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def pieces(base):
    ds = [x for x in Path(RUNS).glob(base + "*") if re.fullmatch(re.escape(base) + r"(-r\d+)*", x.name)]
    return sorted(ds, key=lambda x: int((x / "t_start").read_text()) if (x / "t_start").exists() else 1 << 62)


def load_run(base):
    ds = pieces(base)
    evals, train = {}, {}
    for d in ds:
        ev = defaultdict(list)
        for r in rows(d / "eval_episodes.jsonl"):
            ev[(r.get("resume_step", 0), r["eval"])].append(r)
        for (rs, _), rr in sorted(ev.items()):
            e = {}
            for r in rr:
                e.setdefault(r["seed"], r)
            if len(e) < NEVAL:
                continue
            evals[min(TOTAL, SEG * (rs // SEG + 1))] = dict(piece=d.name, by_seed=e)
        by_rs = defaultdict(list)
        for r in rows(d / "train_episodes.jsonl"):
            by_rs[r.get("resume_step", 0)].append(r)
        for rs, tr in by_rs.items():
            for i in range(len(tr) // NTRAIN):
                train[rs + i + 1] = dict(piece=d.name, rows=tr[i * NTRAIN:(i + 1) * NTRAIN])
    return [d.name for d in ds], evals, train


def boot_ci(x, B, rng):
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), size=(B, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def two_stage_ci(D, B, rng, shared=True):
    """D: (n_seeds, n_episodes) paired differences. Stage 1 resamples training seeds, stage 2 resamples episodes.
    shared=True (primary): one episode draw per replicate, applied to every drawn seed, because all runs are evaluated
    on the SAME 128 held-out scenes (crossed design). shared=False: independent draws per seed (nested design); it
    treats the 3 x 128 evaluations as different scenes and so understates scene variance (3 copies of one run give a
    CI narrower than that run's own)."""
    S, N = D.shape
    si = rng.integers(0, S, size=(B, S))
    if shared:
        ei = rng.integers(0, N, size=(B, N))
        m = np.stack([D[si[b]][:, ei[b]].mean() for b in range(B)])
    else:
        ei = rng.integers(0, N, size=(B, S, N))
        m = D[si[:, :, None], ei].mean(axis=(1, 2))
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def train_stats(train):
    out = []
    for u in sorted(train):
        rr = train[u]["rows"]
        grp = defaultdict(list)
        for r in rr:
            grp[r["seed"]].append(bool(r["success_once"]))
        sizes = sorted({len(v) for v in grp.values()})
        sig = [len(set(v)) > 1 for v in grp.values()]
        out.append(dict(update=u, once=float(np.mean([r["success_once"] for r in rr])),
                        n_groups=len(grp), group_sizes=sizes, frac_signal=float(np.mean(sig))))
    return out


def f3(x):
    return f"{x:.3f}"


def fs(x):
    return f"{x:+.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", default="/outputs/StochRL/t068")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    base = {r["seed"]: r for r in rows(a.base)}
    assert len(base) == NEVAL, f"base has {len(base)} seeds"
    seeds = sorted(base)
    b_once = np.array([base[s]["once"] for s in seeds], float)
    b_end = np.array([base[s]["end"] for s in seeds], float)
    res = dict(base=dict(file=a.base, n=NEVAL, once=float(b_once.mean()), end=float(b_end.mean())),
               B=a.B, rng_seed=a.seed, runs=[], mean3={}, missing=[])

    diffs = {m: {k: [] for k in STEPS} for m in ("once", "end")}
    for rid in a.runs:
        names, evals, train = load_run(rid)
        run = dict(run=rid, pieces=names, evals=[], train=train_stats(train))
        if not names:
            res["missing"].append(rid)
        for k in STEPS:
            if k not in evals:
                res["missing"].append(f"{rid}@{k}")
                continue
            e = evals[k]["by_seed"]
            if set(e) != set(seeds):
                raise SystemExit(f"{rid} step {k}: eval seeds differ from base")
            ent = dict(step=k, piece=evals[k]["piece"], n=len(e),
                       res_abs=float(np.mean([e[s]["res_abs"] for s in seeds])))
            for m, bv, key in (("once", b_once, "success_once"), ("end", b_end, "success_at_end")):
                v = np.array([e[s][key] for s in seeds], float)
                d = v - bv
                ent[m] = float(v.mean())
                ent[f"d_{m}"] = float(d.mean())
                ent[f"d_{m}_ci"] = boot_ci(d, a.B, rng)
                ent[f"{m}_win_loss"] = [int((d > 0).sum()), int((d < 0).sum())]
                diffs[m][k].append(d)
            run["evals"].append(ent)
        tr = run["train"]
        if tr:
            run["train_once_mean"] = float(np.mean([t["once"] for t in tr]))
            run["frac_signal_mean"] = float(np.mean([t["frac_signal"] for t in tr]))
        res["runs"].append(run)

    for m in ("once", "end"):
        for k in STEPS:
            if len(diffs[m][k]) < 2:
                continue
            D = np.stack(diffs[m][k])
            res["mean3"][f"{m}@{k}"] = dict(
                n_seeds=int(D.shape[0]), d=float(D.mean()), per_seed=[float(x) for x in D.mean(1)],
                ci_two_stage=two_stage_ci(D, a.B, rng), ci_two_stage_nested=two_stage_ci(D, a.B, rng, shared=False),
                ci_episode_fixed_seeds=boot_ci(D.mean(0), a.B, rng))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=1))

    L = ["# T068 OFT place_container_plate GRPO residual: seed 0/1/2 짝지은 요약", "",
         f"- base (OFT argmax, held-out {NEVAL}): once {f3(res['base']['once'])}, end {f3(res['base']['end'])}"
         f" (`{a.base}`)",
         f"- 차이 = run − base, 같은 128 seed 짝지음. CI는 percentile bootstrap 95% (B={a.B}, rng seed {a.seed}).",
         "- 3 seed 평균 CI(주): 2단계 bootstrap — seed 복원추출 → episode 복원추출. 모든 run이 같은 128 held-out "
         "장면에서 평가되므로 episode 추출은 한 번 뽑아 모든 seed에 같이 쓴다(교차 설계).",
         "- 참고: nested(각 seed 안에서 episode를 따로 추출; 장면 분산을 과소평가해 더 좁다), seed 집합 고정 episode CI.", ""]
    if res["missing"]:
        L += [f"- **빠진 항목**: {', '.join(res['missing'])}", ""]
    L += ["## seed별 held-out", "", "| run | step | once | Δonce [95% CI] | end | Δend [95% CI] | win/loss (once) | |res| |",
          "|---|---|---|---|---|---|---|---|"]
    for r in res["runs"]:
        for e in r["evals"]:
            L.append(f"| {r['run']} | {e['step']} | {f3(e['once'])} | {fs(e['d_once'])} [{fs(e['d_once_ci'][0])}, "
                     f"{fs(e['d_once_ci'][1])}] | {f3(e['end'])} | {fs(e['d_end'])} [{fs(e['d_end_ci'][0])}, "
                     f"{fs(e['d_end_ci'][1])}] | {e['once_win_loss'][0]}/{e['once_win_loss'][1]} | "
                     f"{e['res_abs']:.4f} |")
    L += ["", "## 3 seed 평균 (base 대비)", "", "| 지표@step | seeds | Δ 평균 | seed별 Δ | 2단계 CI (주) | nested CI | seed 고정 CI |",
          "|---|---|---|---|---|---|---|"]
    for key, v in res["mean3"].items():
        L.append(f"| {key} | {v['n_seeds']} | {fs(v['d'])} | {', '.join(fs(x) for x in v['per_seed'])} | "
                 f"[{fs(v['ci_two_stage'][0])}, {fs(v['ci_two_stage'][1])}] | "
                 f"[{fs(v['ci_two_stage_nested'][0])}, {fs(v['ci_two_stage_nested'][1])}] | "
                 f"[{fs(v['ci_episode_fixed_seeds'][0])}, {fs(v['ci_episode_fixed_seeds'][1])}] |")
    L += ["", "## 학습 중 (업데이트별 64 episode, GRPO 그룹 8 = 한 seed의 4 epoch × 2 env)", ""]
    for r in res["runs"]:
        tr = r["train"]
        if not tr:
            continue
        L.append(f"- {r['run']}: 업데이트 {len(tr)}개, 평균 학습 성공률 {f3(r['train_once_mean'])}, "
                 f"신호 있는 그룹 비율 평균 {f3(r['frac_signal_mean'])}")
        L.append("  - once: " + " ".join(f"{t['once']:.2f}" for t in tr))
        L.append("  - frac_signal: " + " ".join(f"{t['frac_signal']:.2f}" for t in tr))
    (out / "summary_ko.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
