"""T073: re-run the two trained-policy analyses of the report on the update-30 RoboTwin checkpoints (CPU only).

decomp   : T060 A2 within-group variance decomposition of T065 grpo-s0 step 30 (t060_analyze.decomp, unchanged method:
           16 train states x group 8, conditions A-D, state bootstrap 2000) next to the T060 step-27 result
           (/outputs/StochRL/t060/decomp/decomposition.json "grpo27", same 16 states, same noise keys). Adds the paired
           (same states) bootstrap of the 30 - 27 difference of each component.
behavior : T064 RoboTwin residual behavior (t064_analysis functions, unchanged) on the logged step-30 re-evals
           /outputs/StochRL/t073/eval/rt-{g0,g1,g2,p0} (base = T064 rt-base log, base is unchanged). The step-27 numbers are
           recomputed with the same code from /outputs/StochRL/t064/eval (checked against t064_stats.json).
           Figures -> /outputs/StochRL/t073/<T064 name>_u30.{png,pdf}.
episodes : 128-episode paired changes vs base (success_at_end / success_once, rescue / harm) from the T070 update-30
           eval logs /outputs/StochRL/runs/t070-pi05-<run>-u30eval/eval_episodes.jsonl (only when STATUS is done);
           step-27 rows recomputed from the T059/T060 run logs exactly as T064 episode_level.
All results are merged into /outputs/StochRL/t073/t073_stats.json (keys decomp / behavior / episodes, each with u27 and u30).
usage: python vla_residual/t073_analysis.py {decomp|behavior|episodes} [...]
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t060_analyze as D  # noqa: E402
import t064_analysis as A  # noqa: E402

OUT = Path("/outputs/StochRL/t073")
STATS = OUT / "t073_stats.json"
EV27, EV30 = Path("/outputs/StochRL/t064/eval"), OUT / "eval"
RUNS = Path("/outputs/StochRL/runs")
POL_TAGS = ["rt-g0", "rt-g1", "rt-g2", "rt-p0"]
NAMES = {"rt-g0": "GRPO s0", "rt-g1": "GRPO s1", "rt-g2": "GRPO s2", "rt-p0": "PPO s0"}
RUN27 = {"rt-g0": "t059-adjust_bottle-grpo-s0", "rt-g1": "t060-grpo-s1", "rt-g2": "t060-grpo-s2",
         "rt-p0": "t059-adjust_bottle-ppo-s0"}
RUN30 = {"rt-g0": "t070-pi05-grpo-s0-u30eval", "rt-g1": "t070-pi05-grpo-s1-u30eval",
         "rt-g2": "t070-pi05-grpo-s2-u30eval", "rt-p0": "t070-pi05-ppo-s0-u30eval"}


def merge(key, val):
    st = json.loads(STATS.read_text()) if STATS.exists() else {}
    st[key] = val
    STATS.write_text(json.dumps(st, indent=1, default=float))


# ------------------------------------------------------------------ decomposition
COMP = ["xi_A-B", "eps_B-D", "physics_D", "xi_noeps_C-D"]


def comp_vec(y):
    """y: cond -> [n_states, 8] outcomes -> component point values (same definitions as t060_analyze.summarize)."""
    s2 = {c: y[c].var(1, ddof=1).mean() for c in y}
    v = {"xi_A-B": s2["A"] - s2["B"], "eps_B-D": s2["B"] - s2["D"], "physics_D": s2["D"], "xi_noeps_C-D": s2["C"] - s2["D"]}
    for c in y:
        v[f"s2_{c}"] = s2[c]
        v[f"success_{c}"] = y[c].mean()
        v[f"zero_adv_{c}"] = float(((y[c].sum(1) == 0) | (y[c].sum(1) == 8)).mean())
    return v


def load_y(pdir, states):
    by = {}
    for r in D.jl(pdir / "episodes.jsonl"):
        by.setdefault(r["cond"], {}).setdefault(r["seed"], {})[r["slot"]] = r
    return {c: np.array([[int(by[c][s][k]["once"]) for k in range(8)] for s in states], float) for c in "ABCD"}


def decomp():
    D.decomp(OUT / "decomp")  # writes /outputs/StochRL/t073/decomp/decomposition.json (grpo30)
    r30 = json.loads((OUT / "decomp/decomposition.json").read_text())["grpo30"]
    r27 = json.loads(Path("/outputs/StochRL/t060/decomp/decomposition.json").read_text())["grpo27"]
    st27 = json.loads(Path("/outputs/StochRL/t060/decomp/grpo27/meta.json").read_text())["states"]
    st30 = json.loads((OUT / "decomp/grpo30/meta.json").read_text())["states"]
    assert st27 == st30, "state lists differ"
    y27 = load_y(Path("/outputs/StochRL/t060/decomp/grpo27"), st27)
    y30 = load_y(OUT / "decomp/grpo30", st30)
    p27, p30 = comp_vec(y27), comp_vec(y30)
    n = len(st27)
    rng = np.random.RandomState(0)
    bd = []
    for _ in range(2000):
        i = rng.randint(0, n, n)
        a, b = comp_vec({c: y27[c][i] for c in y27}), comp_vec({c: y30[c][i] for c in y30})
        bd.append({k: b[k] - a[k] for k in a})
    diff = {k: dict(point=p30[k] - p27[k], ci95=[float(np.percentile([x[k] for x in bd], q)) for q in (2.5, 97.5)])
            for k in p27}
    # per-state shift of the eps-on group success (A) and C all-same groups
    res = dict(states=st30, u27=dict(point=r27["point"], ci95=r27["ci95"], determinism=r27["determinism"]),
               u30=dict(point=r30["point"], ci95=r30["ci95"], determinism=r30["determinism"],
                        per_state=r30["per_state"]),
               diff_30_minus_27_paired=diff,
               logstd_u30=json.loads((OUT / "decomp/grpo30/meta.json").read_text())["logstd"],
               logstd_u27=json.loads(Path("/outputs/StochRL/t060/decomp/grpo27/meta.json").read_text())["logstd"])
    merge("decomp", res)
    print(json.dumps({k: res[k] for k in ("diff_30_minus_27_paired",)}, indent=1, default=float)[:3000])


# ------------------------------------------------------------------ behavior
def load_logs(ev):
    eps = {"rt-base": None}
    A.EV = EV27
    eps["rt-base"] = A.load_rt("rt-base")
    A.EV = ev
    for t in POL_TAGS:
        eps[t] = A.load_rt(t)
    return eps


def summarize_behavior(eps, figs):
    """Same calls as t064_analysis.main (RoboTwin part). figs=False -> no figures written."""
    saved = A.save
    if not figs:
        A.save = lambda fig, name: A.plt.close(fig)
    else:
        def _save(fig, name):
            saved(fig, name + "_u30")
        A.save = _save
    try:
        st = A.analyze(eps, A.RT_TAGS, "rt")
        absS = st.pop("_absS")
        cases = A.rescue_harm(eps, "rt-base", POL_TAGS, "rt", "seed")
        fm = A.fail_modes(eps, "rt-base", POL_TAGS, "rt", "seed")
    finally:
        A.save = saved
    st["n_logged"] = {t: len(v) for t, v in eps.items()}
    st["cases"] = cases
    st["fail_modes"] = fm
    st["pooled"] = dict(max_abs_s=float(max(v.max() for v in absS.values())),
                        sat_frac=float(np.mean(np.concatenate(list(absS.values())) > A.SAT)),
                        gt05_frac=float(np.mean(np.concatenate(list(absS.values())) > 0.5)))
    # rescue counts by base failure type (64 ep): base type -> success
    st["rescue_by_type"] = {t: {k.split("->")[0]: v for k, v in fm[t].items() if k.endswith("->success")
                                and not k.startswith("success->")} for t in POL_TAGS}
    st["harm_by_type"] = {t: {k.split("->")[1]: v for k, v in fm[t].items() if k.startswith("success->")
                              and k != "success->success"} for t in POL_TAGS}
    return st, absS


def plot_bound_rt(absS):
    fig, ax = A.plt.subplots(figsize=(3.4, 2.3))
    done = set()
    for t, v in absS.items():
        algo = A.RT_TAGS[t][0]
        x = np.sort(v); y = np.arange(1, len(x) + 1) / len(x)
        ax.plot(x, y, color=A.COL[algo], lw=1.4, label=algo if algo not in done else None)
        done.add(algo)
    ax.axvline(A.SAT, color="#333333", lw=0.6, ls=":")
    ax.text(A.SAT, 0.55, f" 포화\n {A.SAT}", fontsize=6.5, color="#333333")
    mx = max(float(v.max()) for v in absS.values())
    sf = 100 * float(np.mean(np.concatenate(list(absS.values())) > A.SAT))
    ax.text(0.98, 0.3, f"최대 |tanh μ| = {mx:.2f}\n|tanh μ|>{A.SAT}: {sf:.1f}%", ha="right", fontsize=6.5,
            transform=ax.transAxes, color="#333333")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    ax.set_xlabel("|tanh μ| (1 = α 경계)"); ax.set_ylabel("누적 비율 (결정 × 차원)")
    ax.set_title("RoboTwin adjust_bottle, 업데이트 30")
    ax.legend(fontsize=6.5, loc="center right", bbox_to_anchor=(0.86, 0.12))
    A.save(fig, "fig_v_bound_cdf_rt_u30")


def plot_dec_compare(s27, s30):
    """Extra: mean |tanh mu| (14-D) by decision, update 27 (dashed) vs 30 (solid), per run."""
    fig, ax = A.plt.subplots(figsize=(3.4, 2.4))
    x = np.arange(1, 5)
    for t in POL_TAGS:
        algo = A.RT_TAGS[t][0]
        for st, ls, lab in ((s27, "--", "27"), (s30, "-", "30")):
            ax.plot(x, st["runs"][t]["s_abs_by_dec"], ls, color=A.COL[algo], lw=1.2, marker="o", ms=3,
                    alpha=0.9, label=f"{algo} 업데이트 {lab}" if t in ("rt-g0", "rt-p0") else None)
    ax.set_xticks(x); ax.set_xlabel("결정 단계 t"); ax.set_ylabel("|tanh μ| (14차원 평균, α 대비)")
    ax.set_ylim(bottom=0); ax.set_title("RoboTwin: 결정별 수정, 27 대 30")
    ax.legend(fontsize=6)
    A.save(fig, "fig_i_decision_curve_rt_27vs30")


def behavior():
    A.OUT = OUT
    e27 = load_logs(EV27)
    s27, _ = summarize_behavior(e27, figs=False)
    ref = json.loads(Path("/outputs/StochRL/t064/t064_stats.json").read_text())
    for t in POL_TAGS:  # recomputation check vs the published T064 numbers
        a, b = s27["runs"][t]["s_abs"], ref["robotwin"]["runs"][t]["s_abs"]
        assert abs(a - b) < 1e-9, (t, a, b)
    assert s27["fail_modes"] == ref["fail_modes"]["robotwin"]
    e30 = load_logs(EV30)
    s30, absS30 = summarize_behavior(e30, figs=True)
    plot_bound_rt(absS30)
    plot_dec_compare(s27, s30)
    # logged-64 vs T070 128-ep eval agreement on the first 64 seeds (when available)
    agree = {}
    for t in POL_TAGS:
        f = RUNS / RUN30[t] / "eval_episodes.jsonl"
        if f.exists():
            ev = {x["seed"]: x for x in A.jl(f)}
            pairs = [(e["succ_end"], bool(ev[e["seed"]]["success_at_end"])) for e in e30[t] if e["seed"] in ev]
            agree[t] = f"{sum(a == b for a, b in pairs)}/{len(pairs)}"
    s30["logged_vs_t070_eval_agree"] = agree
    merge("behavior", dict(u27=s27, u30=s30))
    for t in POL_TAGS:
        r27, r30 = s27["runs"][t], s30["runs"][t]
        print(t, f"succ_end {r27['succ_end']:.3f}->{r30['succ_end']:.3f}  s_abs {r27['s_abs']:.4f}->{r30['s_abs']:.4f}"
                 f"  max {r27['s_abs_q'][3]:.3f}->{r30['s_abs_q'][3]:.3f}  grip clip {r27['limit_clip_by_dim'][6]:.3f}"
                 f"->{r30['limit_clip_by_dim'][6]:.3f}")
    print("fail_modes u30", json.dumps(s30["fail_modes"], indent=0))
    print("agree", agree)


# ------------------------------------------------------------------ 128-episode paired changes
def ep_row(base, d):
    row = {}
    for m in ("success_once", "success_at_end"):
        b = np.array([base[s][m] for s in d]); p = np.array([d[s][m] for s in d])
        diff = p.astype(float) - b
        rng = np.random.RandomState(0)
        bs = diff[rng.randint(0, len(diff), (10000, len(diff)))].mean(1)
        row[m] = dict(base=float(b.mean()), policy=float(p.mean()), rescue=int((~b & p).sum()),
                      harm=int((b & ~p).sum()), n=len(d), diff=float(diff.mean()),
                      diff_ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    return row


def episodes():
    base = {x["seed"]: x for x in A.jl("/outputs/StochRL/t059/base/eval_episodes.jsonl")}
    res = dict(u27={}, u30={}, missing=[])
    for t in POL_TAGS:
        d27 = {x["seed"]: x for x in A.jl(RUNS / RUN27[t] / "eval_episodes.jsonl") if x["resume_step"] == 18}
        res["u27"][NAMES[t]] = ep_row(base, d27)
        rd = RUNS / RUN30[t]
        stt = (rd / "STATUS").read_text().strip() if (rd / "STATUS").exists() else "absent"
        if stt != "done" or not (rd / "eval_episodes.jsonl").exists():
            res["missing"].append(f"{RUN30[t]} (STATUS {stt})")
            continue
        rows = A.jl(rd / "eval_episodes.jsonl")
        d30 = {}
        for x in rows:
            d30.setdefault(x["seed"], x)
        res["u30"][NAMES[t]] = ep_row(base, d30)
        res["u30"][NAMES[t]]["source"] = str(rd / "eval_episodes.jsonl")
        res["u30"][NAMES[t]]["n_rows"] = len(rows)
    merge("episodes", res)
    print(json.dumps(res, indent=1, default=float)[:4000])


if __name__ == "__main__":
    dict(decomp=decomp, behavior=behavior, episodes=episodes)[sys.argv[1]]()
