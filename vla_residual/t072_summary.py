"""T072 summary: OFT RoboTwin GRPO residual runs continued from step 27 to step 30 (held-out 128, paired vs the OFT base).

Each lineage = original run (updates 1-27, eval 9/18/27; T061 / T068) + its T072 continuation (updates 28-30, eval 30,
started from the original step-27 checkpoint with RT_RESUME_STEP=27).
  place_container_plate: t061-place_container_plate-grpo-s0 + t072-oft-pcp-grpo-s0-u30,
                         t068-oft-pcp-grpo-s{1,2}      + t072-oft-pcp-grpo-s{1,2}-u30
  handover_block       : t061-handover_block-grpo-s0  + t072-oft-hb-grpo-s0-u30 (log sigma -2.5)
Base: /outputs/StochRL/t061/base/episodes_{pcp,hb}_direct.jsonl.

Loading reuses t068_summary.py (pieces <id>[-rN], complete 128-seed evals, train chunks of 64 per resume step). The
original run's eval steps follow the t068 rule (9 * (S // 9 + 1), max 27); in a continuation every eval is at step 30
(t061_train.py evaluates only at multiples of 9 and at T061_GLOBAL_TOTAL = 30; segments start at 27).
Train rows: original updates 1-27 + continuation 28-30 (continuation chunks = updates S+1.. for resume step S).

Statistics as in t068_summary.py: per lineage and step once / end, paired difference vs base with episode bootstrap
CI; place 3-seed mean with two-stage (seed -> episode, shared episode draw) bootstrap CI (+ nested and fixed-seed
variants); train success per update 1-30 and the fraction of GRPO groups with signal.
-> <out>/summary.json, <out>/summary_ko.md. Check: step-27 place 3-seed numbers = T068 (0.722 / 0.430, +0.096).
usage: python vla_residual/t072_summary.py [--out /outputs/StochRL/t072] [--B 10000]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t068_summary as t68  # noqa: E402

BASES = {"pcp": "/outputs/StochRL/t061/base/episodes_pcp_direct.jsonl",
         "hb": "/outputs/StochRL/t061/base/episodes_hb_direct.jsonl"}
LINEAGES = [
    ("pcp", 0, "t061-place_container_plate-grpo-s0", "t072-oft-pcp-grpo-s0-u30"),
    ("pcp", 1, "t068-oft-pcp-grpo-s1", "t072-oft-pcp-grpo-s1-u30"),
    ("pcp", 2, "t068-oft-pcp-grpo-s2", "t072-oft-pcp-grpo-s2-u30"),
    ("hb", 0, "t061-handover_block-grpo-s0", "t072-oft-hb-grpo-s0-u30"),
]
STEPS = (9, 18, 27, 30)
FINAL = 30
NEVAL = t68.NEVAL


def load_cont(cid):
    """Continuation pieces: every complete eval -> step 30 (last by t_start wins); train chunks from resume step."""
    names, evals, train = t68.load_run(cid)   # t68 maps resume 27 -> step 27; remap all to FINAL
    ev = {}
    for k in sorted(evals):
        ev[FINAL] = evals[k]
    return names, ev, {u: v for u, v in train.items() if u > 27}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/outputs/StochRL/t072")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    base = {}
    for t, f in BASES.items():
        b = {r["seed"]: r for r in t68.rows(f)}
        assert len(b) == NEVAL, f"{f}: {len(b)} seeds"
        s = sorted(b)
        base[t] = dict(file=f, seeds=s, once=np.array([b[x]["once"] for x in s], float),
                       end=np.array([b[x]["end"] for x in s], float))
    res = dict(base={t: dict(file=v["file"], n=NEVAL, once=float(v["once"].mean()), end=float(v["end"].mean()))
                     for t, v in base.items()},
               B=a.B, rng_seed=a.seed, lineages=[], mean3={}, missing=[])

    diffs = {m: {k: [] for k in STEPS} for m in ("once", "end")}
    vals = {m: {k: [] for k in STEPS} for m in ("once", "end")}
    for task, seed, orig, cont in LINEAGES:
        bs = base[task]
        on, oev, otr = t68.load_run(orig)
        cn, cev, ctr = load_cont(cont)
        evals = {k: v for k, v in oev.items() if k <= 27}
        evals.update(cev)
        train = {u: v for u, v in otr.items() if u <= 27}
        train.update(ctr)
        lin = dict(task=task, seed=seed, orig=orig, cont=cont, orig_pieces=on, cont_pieces=cn, evals=[],
                   train=t68.train_stats(train))
        if not on:
            res["missing"].append(orig)
        if not cn:
            res["missing"].append(cont)
        for k in STEPS:
            if k not in evals:
                res["missing"].append(f"{cont if k == FINAL else orig}@{k}")
                continue
            e = evals[k]["by_seed"]
            if set(e) != set(bs["seeds"]):
                raise SystemExit(f"{orig}/{cont} step {k}: eval seeds differ from base")
            ent = dict(step=k, piece=evals[k]["piece"], n=len(e),
                       res_abs=float(np.mean([e[s]["res_abs"] for s in bs["seeds"]])))
            for m, key in (("once", "success_once"), ("end", "success_at_end")):
                v = np.array([e[s][key] for s in bs["seeds"]], float)
                d = v - bs[m]
                ent[m] = float(v.mean())
                ent[f"d_{m}"] = float(d.mean())
                ent[f"d_{m}_ci"] = t68.boot_ci(d, a.B, rng)
                ent[f"{m}_win_loss"] = [int((d > 0).sum()), int((d < 0).sum())]
                if task == "pcp":
                    diffs[m][k].append(d)
                    vals[m][k].append(float(v.mean()))
            lin["evals"].append(ent)
        tr = lin["train"]
        if tr:
            lin["n_updates"] = len(tr)
            lin["train_once_mean"] = float(np.mean([t["once"] for t in tr]))
            lin["frac_signal_mean"] = float(np.mean([t["frac_signal"] for t in tr]))
            late = [t for t in tr if t["update"] > 27]
            if late:
                lin["train_once_28_30"] = float(np.mean([t["once"] for t in late]))
                lin["frac_signal_28_30"] = float(np.mean([t["frac_signal"] for t in late]))
        res["lineages"].append(lin)

    for m in ("once", "end"):
        for k in STEPS:
            if len(diffs[m][k]) < 2:
                continue
            D = np.stack(diffs[m][k])
            res["mean3"][f"{m}@{k}"] = dict(
                n_seeds=int(D.shape[0]), mean=float(np.mean(vals[m][k])), d=float(D.mean()),
                per_seed=[float(x) for x in D.mean(1)],
                ci_two_stage=t68.two_stage_ci(D, a.B, rng),
                ci_two_stage_nested=t68.two_stage_ci(D, a.B, rng, shared=False),
                ci_episode_fixed_seeds=t68.boot_ci(D.mean(0), a.B, rng))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=1))

    f3, fs = t68.f3, t68.fs
    L = ["# T072 OFT RoboTwin GRPO residual: 30 업데이트 요약 (27 → 30 이어 학습)", ""]
    for t, b in res["base"].items():
        L.append(f"- base {t} (OFT argmax, held-out {NEVAL}): once {f3(b['once'])}, end {f3(b['end'])} (`{b['file']}`)")
    L += ["- 업데이트 1–27은 원래 run(T061/T068), 28–30은 T072 이어 학습(원래 step-27 checkpoint에서, RT_RESUME_STEP 27).",
          f"- 차이 = run − base, 같은 128 seed 짝지음. CI는 percentile bootstrap 95% (B={a.B}, rng seed {a.seed}).",
          "- place 3 seed 평균 CI(주): 2단계 bootstrap — seed 복원추출 → episode 복원추출(한 번 뽑아 모든 seed 공유, "
          "교차 설계). 참고: nested, seed 집합 고정 episode CI.",
          "- handover_block은 policy가 성공을 되돌려 end가 base에서 0이므로 once가 주 지표.", ""]
    if res["missing"]:
        L += [f"- **빠진 항목**: {', '.join(res['missing'])}", ""]
    L += ["## seed별 held-out", "",
          "| task | seed | step | once | Δonce [95% CI] | end | Δend [95% CI] | win/loss (once) | |res| |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in res["lineages"]:
        for e in r["evals"]:
            L.append(f"| {r['task']} | {r['seed']} | {e['step']} | {f3(e['once'])} | {fs(e['d_once'])} "
                     f"[{fs(e['d_once_ci'][0])}, {fs(e['d_once_ci'][1])}] | {f3(e['end'])} | {fs(e['d_end'])} "
                     f"[{fs(e['d_end_ci'][0])}, {fs(e['d_end_ci'][1])}] | {e['once_win_loss'][0]}/"
                     f"{e['once_win_loss'][1]} | {e['res_abs']:.4f} |")
    L += ["", "## place_container_plate 3 seed 평균 (base 대비)", "",
          "| 지표@step | seeds | 평균 | Δ 평균 | seed별 Δ | 2단계 CI (주) | nested CI | seed 고정 CI |",
          "|---|---|---|---|---|---|---|---|"]
    for key, v in res["mean3"].items():
        L.append(f"| {key} | {v['n_seeds']} | {f3(v['mean'])} | {fs(v['d'])} | "
                 f"{', '.join(fs(x) for x in v['per_seed'])} | "
                 f"[{fs(v['ci_two_stage'][0])}, {fs(v['ci_two_stage'][1])}] | "
                 f"[{fs(v['ci_two_stage_nested'][0])}, {fs(v['ci_two_stage_nested'][1])}] | "
                 f"[{fs(v['ci_episode_fixed_seeds'][0])}, {fs(v['ci_episode_fixed_seeds'][1])}] |")
    L += ["", "## 학습 중 (업데이트별 64 episode, GRPO 그룹 8 = 한 seed의 4 epoch × 2 env)", ""]
    for r in res["lineages"]:
        tr = r["train"]
        if not tr:
            continue
        s = (f"- {r['task']} s{r['seed']}: 업데이트 {len(tr)}개 ({tr[0]['update']}–{tr[-1]['update']}), "
             f"평균 학습 성공률 {f3(r['train_once_mean'])}, 신호 있는 그룹 비율 평균 {f3(r['frac_signal_mean'])}")
        if "train_once_28_30" in r:
            s += f"; 28–30: 성공률 {f3(r['train_once_28_30'])}, 신호 비율 {f3(r['frac_signal_28_30'])}"
        L.append(s)
        L.append("  - once: " + " ".join(f"{t['once']:.2f}" for t in tr))
        L.append("  - frac_signal: " + " ".join(f"{t['frac_signal']:.2f}" for t in tr))
    (out / "summary_ko.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
