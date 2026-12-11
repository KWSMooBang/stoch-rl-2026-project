"""T071: pi0 RoboTwin adjust_bottle (+DR) GRPO vs PPO, 3 seeds, at 30 updates (t069_summary.py extended).

Each algorithm run = the original run (updates 1-27, evals 9/18/27: t063-pi0-grpo-s0, t069-pi0-{grpo,ppo}-s*) +
its continuation t071-pi0-<algo>-s<k>-u30 (resumed from the update-27 checkpoint: train updates 28-30, eval at 30).
Both run dirs are read with t069_summary's loaders (TOTAL set to 30, so a process resumed from 27 evaluates at 30 and
one resumed from 18 still at 27) and merged (evals by step, train rows by update).

Statistics = t069_summary.py:
  - per run and step: once / end, paired difference vs base (0.609/0.609) with seed bootstrap CI (default_rng(0) per
    run, steps in order -> 9/18/27 unchanged), wins / losses, exact McNemar p
  - per algorithm (3 seeds) mean success and difference vs base with a two-stage bootstrap (seeds, then episodes)
  - GRPO - PPO with seeds paired (s0-s0, s1-s1, s2-s2), two-stage bootstrap
  - steps 9/18/27 use default_rng(1) in exactly t069_summary's order (so they reproduce t069/summary.json bit for
    bit); step 30 uses its own default_rng(30)
  - training success (once) per update 1-30, block means 1-9 / 10-18 / 19-27 / 28-30; GRPO groups with signal
    (fraction of the 8 groups per update with 0 < successes < 8) over 1-30; GPU-h original + continuation
Check: --check asserts the 27-update reproduction (GRPO 0.781, PPO 0.797 3-seed once means; all step-27 algo and
GRPO-PPO entries equal to /outputs/StochRL/t069/summary.json; t063-pi0-grpo-s0 +0.1406 [+0.0781, +0.2109]).
usage: python vla_residual/t071_summary.py [--check] [--allow_missing] [--upto27 --out <tmp dir>]
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t069_summary as t69  # noqa: E402

t69.TOTAL = 30
ORIG = {"grpo": ["t063-pi0-grpo-s0", "t069-pi0-grpo-s1", "t069-pi0-grpo-s2"],
        "ppo": ["t069-pi0-ppo-s0", "t069-pi0-ppo-s1", "t069-pi0-ppo-s2"]}
OLD_STEPS, NEW_STEP = (9, 18, 27), 30
STEPS = OLD_STEPS + (NEW_STEP,)
METRICS = t69.METRICS
T069_SUMMARY = "/outputs/StochRL/t069/summary.json"


def u30_id(orig_id):
    algo, s = re.search(r"pi0-(grpo|ppo)-s(\d+)$", orig_id).groups()
    return f"t071-pi0-{algo}-s{s}-u30"


def load_merged(orig_id):
    a = t69.load_run(orig_id)
    b = t69.load_run(u30_id(orig_id))
    evals = {k: v for k, v in a["evals"].items() if k in OLD_STEPS}
    if NEW_STEP in b["evals"]:
        evals[NEW_STEP] = b["evals"][NEW_STEP]
    train = {u: e for u, e in a["train"].items() if u <= 27}
    train.update({u: e for u, e in b["train"].items() if 27 < u <= 30})
    return dict(id=orig_id, u30=u30_id(orig_id), evals=evals, train=train, dir=a["dir"])


def algo_block(rs, steps, rng, base):
    res = {}
    for step in steps:
        res[step] = {}
        for m in METRICS:
            d, n = t69.ep_matrix(rs, step, m, base=base)
            x, _ = t69.ep_matrix(rs, step, m)
            res[step][m] = dict(n_ep=n, success=t69.two_stage(x, rng), diff_vs_base=t69.two_stage(d, rng))
    return res


def gm_block(Gs, Ps, steps, rng):
    res = {}
    for step in steps:
        res[step] = {}
        for m in METRICS:
            d, n = t69.ep_matrix(Gs, step, m, other=Ps)
            res[step][m] = dict(n_ep=n, **t69.two_stage(d, rng))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=t69.BASE)
    ap.add_argument("--out", default="/outputs/StochRL/t071")
    ap.add_argument("--check", action="store_true", help="assert the 27-update reproduction of t069/summary.json")
    ap.add_argument("--allow_missing", action="store_true", help="skip runs without all 4 evaluations")
    ap.add_argument("--upto27", action="store_true", help="steps 9/18/27 only (reproduction test before the u30 runs)")
    a = ap.parse_args()
    base = {r["seed"]: r for r in t69.rows(a.base)}
    assert len(base) == 128, len(base)
    algos = {}
    for name, ids in ORIG.items():
        rs = []
        for i in ids:
            r = load_merged(i)
            need = OLD_STEPS if a.upto27 else STEPS
            if not all(s in r["evals"] for s in need):
                msg = f"{i} (+{r['u30']}): evals at {sorted(r['evals'])}, need {need}"
                if not a.allow_missing:
                    raise SystemExit(msg)
                print("[t071] skip", msg)
                continue
            rs.append(r)
        algos[name] = rs

    out = dict(base=dict(path=a.base, **{m: round(float(np.mean([r[m] for r in base.values()])), 4) for m in METRICS}),
               runs={}, algo={}, grpo_minus_ppo={})
    for name, rs in algos.items():
        for r in rs:
            tr = {u: round(float(np.mean([e["success_once"] for e in eps])), 4) for u, eps in sorted(r["train"].items())}
            h0, h1 = t69.gpu_h(r["id"]), t69.gpu_h(r["u30"])
            out["runs"][r["id"]] = dict(algo=name, u30_run=r["u30"], vs_base=t69.paired_vs_base(r, base),
                                        train_once=tr,
                                        train_once_mean=round(float(np.mean(list(tr.values()))), 4) if tr else None,
                                        informative=t69.informative(r) if name == "grpo" else None,
                                        gpu_h=dict(orig=h0, u30=h1, total=None if h0 is None or h1 is None
                                                   else round(h0 + h1, 3)))
    sd = lambda rid: int(re.search(r"-s(\d+)$", rid).group(1))
    G = {sd(r["id"]): r for r in algos["grpo"]}
    P = {sd(r["id"]): r for r in algos["ppo"]}
    common = sorted(set(G) & set(P))
    # steps 9/18/27: the exact random stream of t069_summary.py (grpo, ppo, then GRPO-PPO)
    rng1, rng30 = np.random.default_rng(1), np.random.default_rng(NEW_STEP)
    for name, rs in algos.items():
        if not rs:
            continue
        res = dict(runs=[r["id"] for r in rs], u30_runs=[r["u30"] for r in rs])
        res.update(algo_block(rs, OLD_STEPS, rng1, base))
        out["algo"][name] = res
    if common:
        gm = dict(pairs=[[G[s]["id"], P[s]["id"]] for s in common])
        gm.update(gm_block([G[s] for s in common], [P[s] for s in common], OLD_STEPS, rng1))
        out["grpo_minus_ppo"] = gm
    # step 30: own stream
    for name, rs in algos.items():
        if rs and not a.upto27:
            out["algo"][name].update(algo_block(rs, (NEW_STEP,), rng30, base))
    if common and not a.upto27:
        out["grpo_minus_ppo"].update(gm_block([G[s] for s in common], [P[s] for s in common], (NEW_STEP,), rng30))
    for name, rs in algos.items():
        if not rs:
            continue
        res = out["algo"][name]
        ups = sorted(set.intersection(*[set(r["train"]) for r in rs]))
        res["train_once_mean"] = {u: round(float(np.mean([np.mean([e["success_once"] for e in r["train"][u]])
                                                          for r in rs])), 4) for u in ups}
        if name == "grpo":
            inf = [out["runs"][r["id"]]["informative"]["mean"] for r in rs]
            res["informative_mean"] = round(float(np.mean([v for v in inf if v is not None])), 4)
        hs = [out["runs"][r["id"]]["gpu_h"]["u30"] for r in rs]
        res["gpu_h_u30"] = dict(per_run=hs, mean=round(float(np.mean([h for h in hs if h is not None])), 3)
                                if any(h is not None for h in hs) else None)

    if a.check:
        ref = json.loads(Path(T069_SUMMARY).read_text())
        mine = json.loads(json.dumps(out, default=lambda o: o.item() if isinstance(o, np.generic) else o))
        g27 = mine["algo"]["grpo"]["27"]["success_once"]["success"]["mean"]
        p27 = mine["algo"]["ppo"]["27"]["success_once"]["success"]["mean"]
        print(f"[t071] check 27 updates: GRPO {g27:.4f} PPO {p27:.4f} (T069 0.781 / 0.797)")
        assert round(g27, 3) == 0.781 and round(p27, 3) == 0.797, (g27, p27)
        for k in ("grpo", "ppo"):
            for st in ("9", "18", "27"):
                assert mine["algo"][k][st] == ref["algo"][k][st], (k, st)
        for st in ("9", "18", "27"):
            assert mine["grpo_minus_ppo"][st] == ref["grpo_minus_ppo"][st], st
        for rid in mine["runs"]:
            for st in ("9", "18", "27"):
                assert mine["runs"][rid]["vs_base"][st] == ref["runs"][rid]["vs_base"][st], (rid, st)
            for u in range(1, 28):
                assert mine["runs"][rid]["train_once"][str(u)] == ref["runs"][rid]["train_once"][str(u)], (rid, u)
        c = mine["runs"]["t063-pi0-grpo-s0"]["vs_base"]["27"]["success_once"]
        assert c["diff"] == 0.1406 and c["ci95"] == [0.0781, 0.2109], c
        out["check_t069_27"] = dict(grpo_once=g27, ppo_once=p27, identical_to_t069_summary=True, ok=True)

    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    js = json.dumps(out, indent=1, default=lambda o: o if not isinstance(o, np.generic) else o.item())
    (od / "summary.json").write_text(js)
    (od / "summary_ko.md").write_text(report_ko(json.loads(js)))
    print(report_ko(json.loads(js)))


f3, ci = t69.f3, t69.ci


def report_ko(o):
    L = ["# T071 π0 RoboTwin adjust_bottle(+DR): GRPO vs PPO 3 seed, 30 업데이트", "",
         f"base (π0, held-out 128): once {o['base']['success_once']:.3f} / end {o['base']['success_at_end']:.3f}"
         f" (`{o['base']['path']}`). 각 run = 원래 run(1–27) + t071 이어 학습(28–30, 27 ckpt에서 재개).", "",
         "## 3 seed 평균, 업데이트 30 (2단계 bootstrap: seed → episode)", "",
         "| algo | step | once [CI] | Δonce vs base [CI] | end | Δend vs base [CI] | seed별 once |",
         "|---|---|---|---|---|---|---|"]
    for st in (str(NEW_STEP), "27"):
        for name, a in o["algo"].items():
            if st not in a:
                continue
            v = a[st]
            L.append(f"| {name} (n={len(a['runs'])}) | {st} | {v['success_once']['success']['mean']:.3f} "
                     f"{ci(v['success_once']['success']['ci95'])} | "
                     f"{v['success_once']['diff_vs_base']['mean']:+.3f} {ci(v['success_once']['diff_vs_base']['ci95'])} | "
                     f"{v['success_at_end']['success']['mean']:.3f} | "
                     f"{v['success_at_end']['diff_vs_base']['mean']:+.3f} {ci(v['success_at_end']['diff_vs_base']['ci95'])} | "
                     f"{', '.join(f'{x:.3f}' for x in v['success_once']['success']['per_seed'])} |")
    gm = o.get("grpo_minus_ppo") or {}
    if gm:
        L += ["", f"## GRPO − PPO (같은 seed끼리 짝지음; 2단계 bootstrap)", "",
              "| step | Δonce [CI] | seed별 | Δend [CI] | seed별 |", "|---|---|---|---|---|"]
        for st in [str(s) for s in STEPS]:
            if st not in gm:
                continue
            v = gm[st]
            L.append(f"| {st} | {v['success_once']['mean']:+.3f} {ci(v['success_once']['ci95'])} | "
                     f"{', '.join(f'{x:+.3f}' for x in v['success_once']['per_seed'])} | "
                     f"{v['success_at_end']['mean']:+.3f} {ci(v['success_at_end']['ci95'])} | "
                     f"{', '.join(f'{x:+.3f}' for x in v['success_at_end']['per_seed'])} |")
    L += ["", "## run별 held-out 성공률과 base 대비 짝지은 차이 (seed bootstrap 95% CI, McNemar p)", "",
          "| run | step | once | end | Δonce [CI] | Δend [CI] | W/L (once) | p (once) |", "|---|---|---|---|---|---|---|---|"]
    for rid, r in o["runs"].items():
        for st, v in sorted(r["vs_base"].items(), key=lambda kv: int(kv[0])):
            so, se = v["success_once"], v["success_at_end"]
            L.append(f"| {rid if int(st) < NEW_STEP else r['u30_run']} | {st} | {so['run']:.3f} | {se['run']:.3f} | "
                     f"{so['diff']:+.3f} {ci(so['ci95'])} | {se['diff']:+.3f} {ci(se['ci95'])} | "
                     f"{so['wins']}/{so['losses']} | {so['mcnemar_p']:.3g} |")
    L += ["", "## 학습 중 성공률 (train once, 64 episode/업데이트), GRPO 신호 그룹 비율 (1–30), GPU-h", "",
          "| run | 평균 1–30 | 1–9 | 10–18 | 19–27 | 28–30 | 신호 그룹 비율 | GPU-h 원래 + 이어 학습 |",
          "|---|---|---|---|---|---|---|---|"]
    for rid, r in o["runs"].items():
        t = {int(k): v for k, v in r["train_once"].items()}
        blk = [np.mean([t[u] for u in range(lo, hi + 1) if u in t]) if any(u in t for u in range(lo, hi + 1)) else None
               for lo, hi in ((1, 9), (10, 18), (19, 27), (28, 30))]
        inf = r["informative"]["mean"] if r["informative"] else None
        g = r["gpu_h"]
        L.append(f"| {rid} | {f3(r['train_once_mean'])} | {' | '.join(f3(b) for b in blk)} | {f3(inf)} | "
                 f"{f3(g['orig'])} + {f3(g['u30'])} |")
    for name, a in o["algo"].items():
        tm = {int(k): v for k, v in a["train_once_mean"].items()}
        L.append(f"\n{name}: 3 seed 평균 train once 1–30 {f3(float(np.mean(list(tm.values()))) if tm else None)}"
                 f", 28–30 {f3(float(np.mean([tm[u] for u in (28, 29, 30) if u in tm])) if any(u in tm for u in (28, 29, 30)) else None)}"
                 f"; 이어 학습 GPU-h/run {f3(a['gpu_h_u30']['mean'])}" +
                 (f"; 신호 그룹 비율 평균 {f3(a.get('informative_mean'))}" if name == "grpo" else ""))
    if "check_t069_27" in o:
        c = o["check_t069_27"]
        L += ["", f"검증: 27 업데이트 재현 GRPO {c['grpo_once']:.3f} / PPO {c['ppo_once']:.3f} (T069 0.781 / 0.797); "
                  "step 9/18/27 표·train 1–27이 t069/summary.json과 동일"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
