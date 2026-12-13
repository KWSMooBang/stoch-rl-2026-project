"""T075 part 1: learning curves for the report from existing logs / evaluations only (CPU, read-only on run dirs).

  CUDA_VISIBLE_DEVICES= /workspace/data0/t058/venv/bin/python -I analysis/t075_curves.py --out /outputs/StochRL/t075

Only measured points are drawn (markers); lines just connect them. Nothing is interpolated.
Outputs: curves.pdf / curves.png (matplotlib preview), curves_data.csv, curves_pgfplots.tex, curves_check.json.

(a) RoboTwin adjust_bottle (+DR), pi0.5, GRPO vs PPO, seeds 0-2.
    held-out once on the 128 held-out seeds: update 0 = frozen base (t059/base), 9/18/27 = in-training eval at the end of
    each 9-update process segment (eval_episodes.jsonl resume_step r -> update r+9), 30 = T070 eval-only of the T065
    step-30 checkpoint (t070-pi05-*-u30eval, resume_step 30).
    training rollout once success: 64 episodes per update with residual noise on (train_episodes.jsonl, update =
    resume_step + line//64 + 1); updates 28-30 from the first 192 lines of t065-*-u54 (resume_step 27).
(b) ManiSkill PutOnPlate, pi0.5, GRPO vs PPO, seeds 0-2, 0.29M-step T050 runs (the T051 set).
    in-training val every 11 updates (128 eids, noise rep 0), final = final_256 of the last checkpoint (128 eids x noise
    rep 0/1 = 256). The in-training eval at update 66 is the same checkpoint (rep 0 only) -> kept in the csv, not drawn.
    x = env steps of that run (mean over seeds for the mean line). update 0 = B0 (t050/b0 rep 0/1, 256).
(c) RoboTwin GRPO held-out once for log sigma -2.5 / -1.5 / -0.5, seeds 0 and 1 (as Table 3).
    -2.5 / -0.5: t060/t062 runs for 9/18/27 and t070-grpo-sig*-u30 for 30 (resume_step 27 -> update 30).
    -1.5: the panel (a) GRPO seeds 0 and 1.
"""
import argparse
import csv
import json
import os

import numpy as np

RUNS = "/outputs/StochRL/runs"
RT_BASE = "/outputs/StochRL/t059/base/eval_episodes.jsonl"
MS_B0 = "/outputs/StochRL/t050/b0"
REPORT = "/outputs/StochRL/report/neurips/main.tex"

RT = {  # algo -> seed -> dict(pieces for 1-27, u54 run for train 28-30, u30 eval run)
    "GRPO": {0: ("t059-adjust_bottle-grpo-s0",), 1: ("t060-grpo-s1",), 2: ("t060-grpo-s2",)},
    "PPO": {0: ("t059-adjust_bottle-ppo-s0",), 1: ("t062-ppo-s1",), 2: ("t062-ppo-s2",)},
}
MS = {"GRPO": ["t050-grpo-s0", "t050-grpo-s1-r1", "t050-grpo-s2-r1"],
      "PPO": ["t050-ppo-s0-r2", "t050-ppo-s1-r1", "t050-ppo-s2"]}
SIG = {"-2.5": {0: ["t060-grpo-sig25-s0", "t070-grpo-sig25-s0-u30"], 1: ["t062-grpo-sig25-s1", "t070-grpo-sig25-s1-u30"]},
       "-0.5": {0: ["t060-grpo-sig05-s0", "t070-grpo-sig05-s0-u30"], 1: ["t062-grpo-sig05-s1-r1", "t070-grpo-sig05-s1-u30"]},
       "-1.5": {0: ["t059-adjust_bottle-grpo-s0", "t070-pi05-grpo-s0-u30eval"],
                1: ["t060-grpo-s1", "t070-pi05-grpo-s1-u30eval"]}}

# report colours (main.tex): accent = RGB(37,99,235), muted = RGB(150,150,150)
ACCENT = (37 / 255, 99 / 255, 235 / 255)
MUTED = (150 / 255, 150 / 255, 150 / 255)


def jl(p):
    return [json.loads(x) for x in open(p) if x.strip()]


def eval_offset(run):
    """update at which an eval with resume_step r was taken: eval-only runs (u30eval) evaluate the step-r checkpoint,
    T070 3-update continuations evaluate after updates r+1..r+3, T059-style 9-update segments after r+9."""
    if run.endswith("u30eval"):
        return 0
    if run.startswith("t070-") and run.endswith("-u30"):
        return 3
    return 9


def rt_heldout(run):
    """-> {update: (once, end, n)}"""
    by = {}
    for x in jl(os.path.join(RUNS, run, "eval_episodes.jsonl")):
        by.setdefault(x["resume_step"] + eval_offset(run), []).append((x["success_once"], x["success_at_end"]))
    out = {}
    for u, v in by.items():
        v = np.array(v, float)
        assert len(v) == 128, (run, u, len(v))
        out[u] = (v[:, 0].mean(), v[:, 1].mean(), len(v))
    return out


def rt_train(run, max_update=None):
    """-> {update: (once, n)} for 64-episode updates."""
    segs = {}
    for t in jl(os.path.join(RUNS, run, "train_episodes.jsonl")):
        segs.setdefault(t["resume_step"], []).append(t)
    out = {}
    for rs, eps in segs.items():
        assert len(eps) % 64 == 0, (run, rs, len(eps))
        for i in range(len(eps) // 64):
            u = rs + i + 1
            if max_update is None or u <= max_update:
                out[u] = (np.mean([e["success_once"] for e in eps[i * 64:(i + 1) * 64]]), 64)
    return out


def rt_base():
    v = np.array([(x["success_once"], x["success_at_end"]) for x in jl(RT_BASE)], float)
    assert len(v) == 128
    return v[:, 0].mean(), v[:, 1].mean(), len(v)


def ms_b0():
    v = []
    for r in (0, 1):
        v += [(x["success_once"], x["success_at_end"]) for x in jl(os.path.join(MS_B0, f"rep{r}", "eval_episodes.jsonl"))]
    v = np.array(v, float)
    assert len(v) == 256
    return v[:, 0].mean(), v[:, 1].mean(), len(v)


def collect():
    rows = []  # dict(panel, cond, seed, run, x, x_kind, metric, value, n_episodes, note)

    def add(**k):
        rows.append(k)

    bo, be, bn = rt_base()
    for algo, seeds in RT.items():
        for s, (r27,) in seeds.items():
            add(panel="a", cond=algo, seed=s, run="t059/base", x=0, x_kind="update", metric="heldout_once", value=bo,
                n_episodes=bn, note="frozen base pi0.5")
            for u, (o, e, n) in sorted(rt_heldout(r27).items()):
                add(panel="a", cond=algo, seed=s, run=r27, x=u, x_kind="update", metric="heldout_once", value=o,
                    n_episodes=n, note="in-training eval")
                add(panel="a", cond=algo, seed=s, run=r27, x=u, x_kind="update", metric="heldout_end", value=e,
                    n_episodes=n, note="in-training eval")
            r30 = f"t070-pi05-{algo.lower()}-s{s}-u30eval"
            (o, e, n), = rt_heldout(r30).values()
            add(panel="a", cond=algo, seed=s, run=r30, x=30, x_kind="update", metric="heldout_once", value=o, n_episodes=n,
                note="T070 eval-only of T065 step-30 ckpt")
            add(panel="a", cond=algo, seed=s, run=r30, x=30, x_kind="update", metric="heldout_end", value=e, n_episodes=n,
                note="T070 eval-only of T065 step-30 ckpt")
            tr = rt_train(r27)
            assert sorted(tr) == list(range(1, 28))
            u54 = f"t065-{algo.lower()}-s{s}-u54"
            tr.update({u: v for u, v in rt_train(u54, 30).items() if u > 27})
            assert sorted(tr) == list(range(1, 31)), sorted(tr)
            for u in range(1, 31):
                add(panel="a", cond=algo, seed=s, run=r27 if u <= 27 else u54, x=u, x_kind="update",
                    metric="train_once", value=tr[u][0], n_episodes=tr[u][1], note="training rollouts, residual noise on")

    mo, me, mn = ms_b0()
    for algo, runs in MS.items():
        for s, run in enumerate(runs):
            m = json.load(open(os.path.join(RUNS, run, "metrics.json")))
            for k, (key, val) in enumerate((("heldout_once", mo), ("heldout_end", me))):
                add(panel="b", cond=algo, seed=s, run="t050/b0", x=0, x_kind="env_steps", metric=key, value=val,
                    n_episodes=mn, note="B0 frozen base, rep 0+1", update=0)
            for c in m["eval_curve"]:
                if c["update"] == 0:
                    continue  # B0 rep 0 only; the 256-episode B0 above is used instead
                note = "in-training val, rep 0" + (" (same ckpt as final_256, not drawn)" if c["update"] == m["train_updates"] else "")
                for key, f in (("heldout_once", "success_once"), ("heldout_end", "success_at_end")):
                    add(panel="b", cond=algo, seed=s, run=run, x=c["env_steps"], x_kind="env_steps", metric=key,
                        value=c[f], n_episodes=c["n"], note=note, update=c["update"])
            f = m["final_256"]
            for key, fk in (("heldout_once", "success_once"), ("heldout_end", "success_at_end")):
                add(panel="b", cond=algo, seed=s, run=run, x=m["train_env_steps"], x_kind="env_steps", metric=key,
                    value=f[fk], n_episodes=f["n"], note="final_256, last ckpt", update=m["train_updates"])

    for cond, seeds in SIG.items():
        for s, (r27, r30) in seeds.items():
            add(panel="c", cond=f"logsig {cond}", seed=s, run="t059/base", x=0, x_kind="update", metric="heldout_once",
                value=bo, n_episodes=bn, note="frozen base pi0.5")
            pts = rt_heldout(r27)
            p30 = rt_heldout(r30)
            assert list(p30) == [30], (r30, list(p30))
            pts.update(p30)
            for u, (o, e, n) in sorted(pts.items()):
                add(panel="c", cond=f"logsig {cond}", seed=s, run=r27 if u < 30 else r30, x=u, x_kind="update",
                    metric="heldout_once", value=o, n_episodes=n, note="held-out eval")
    for r in rows:
        r.setdefault("update", r["x"] if r["x_kind"] == "update" else "")
    return rows


def series(rows, panel, cond, metric, drawn=True):
    """-> xs (mean over seeds), mean, min, max, per-seed matrix; aligned by update index."""
    rs = [r for r in rows if r["panel"] == panel and r["cond"] == cond and r["metric"] == metric
          and not (drawn and "not drawn" in r["note"])]
    ups = sorted({r["update"] for r in rs})
    seeds = sorted({r["seed"] for r in rs})
    V = np.array([[next(r["value"] for r in rs if r["update"] == u and r["seed"] == s) for s in seeds] for u in ups])
    X = np.array([[next(r["x"] for r in rs if r["update"] == u and r["seed"] == s) for s in seeds] for u in ups], float)
    return X.mean(1), V.mean(1), V.min(1), V.max(1), V, ups


# ------------------------------------------------------------------ matplotlib preview
def plot(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.5))
    st = dict(GRPO=dict(c=ACCENT, m="o"), PPO=dict(c=MUTED, m="^"))
    bo = rt_base()[0]
    a = ax[0]
    for algo in ("GRPO", "PPO"):
        x, m, lo, hi, _, _ = series(rows, "a", algo, "train_once")
        a.plot(x, m, color=st[algo]["c"], lw=0.6, alpha=0.4)
        x, m, lo, hi, _, _ = series(rows, "a", algo, "heldout_once")
        a.fill_between(x, lo, hi, color=st[algo]["c"], alpha=0.15, lw=0)
        a.plot(x, m, color=st[algo]["c"], marker=st[algo]["m"], ms=4, lw=1.5)
    a.axhline(bo, color="k", ls=":", lw=1)
    a.set(xlabel="Policy update", ylabel="Success rate", title="(a) RoboTwin, π0.5", xticks=[0, 9, 18, 27, 30], xticklabels=["0", "9", "18", "", "30"], ylim=(0.25, 0.85))
    a = ax[1]
    mo, me, _ = ms_b0()
    for algo in ("GRPO", "PPO"):
        for metric, ls in (("heldout_once", "-"), ("heldout_end", "--")):
            x, m, lo, hi, _, _ = series(rows, "b", algo, metric)
            a.fill_between(x / 1e6, lo, hi, color=st[algo]["c"], alpha=0.12, lw=0)
            a.plot(x / 1e6, m, color=st[algo]["c"], marker=st[algo]["m"], ms=4, lw=1.5, ls=ls,
                   mfc=st[algo]["c"] if ls == "-" else "white")
    a.axhline(mo, color="k", ls=":", lw=1)
    a.axhline(me, color="k", ls=":", lw=1)
    a.set(xlabel="Environment steps (M)", title="(b) ManiSkill, π0.5", ylim=(0.25, 0.85))
    a = ax[2]
    for cond, shade in (("-2.5", 0.35), ("-1.5", 0.65), ("-0.5", 1.0)):
        c = tuple(1 - shade * (1 - v) for v in ACCENT)
        x, m, lo, hi, _, _ = series(rows, "c", f"logsig {cond}", "heldout_once")
        a.plot(x, m, color=c, marker="o", ms=4, lw=1.5, label=cond.replace("-", "−"))
    a.legend(loc="lower right", frameon=False, fontsize=7, title="log σ", title_fontsize=7)
    a.axhline(bo, color="k", ls=":", lw=1)
    a.set(xlabel="Policy update", title="(c) RoboTwin GRPO, log σ", xticks=[0, 9, 18, 27, 30], xticklabels=["0", "9", "18", "", "30"], ylim=(0.25, 0.85))
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=ACCENT, marker="o", ms=4, lw=1.5), Line2D([], [], color=MUTED, marker="^", ms=4, lw=1.5),
         Line2D([], [], color="k", lw=1.5), Line2D([], [], color="k", lw=1.5, ls="--"),
         Line2D([], [], color="k", lw=0.6, alpha=0.4), Line2D([], [], color="k", lw=1, ls=":")]
    fig.legend(h, ["GRPO", "PPO", "once", "end", "training rollouts (once)", "frozen base"], loc="lower center",
               ncol=6, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"curves.{ext}"), dpi=200)


# ------------------------------------------------------------------ pgfplots
def coords(x, y, xs=1.0):
    return " ".join(f"({xi * xs:.4g},{yi:.4f})" for xi, yi in zip(x, y))


def band(x, lo, hi, xs=1.0):
    return coords(x, hi, xs) + " " + coords(x[::-1], lo[::-1], xs)


def pgf(rows):
    bo = rt_base()[0]
    mo, me, _ = ms_b0()
    L = []
    w = L.append
    w("% T075 learning curves (generated by analysis/t075_curves.py; data in /outputs/StochRL/t075/curves_data.csv).")
    w("% Needs only the report preamble: pgfplots + \\usepgfplotslibrary{groupplots}, colours accent and muted.")
    w("\\begin{figure}[t]")
    w("  \\centering")
    w("  \\begin{tikzpicture}")
    w("    \\begin{groupplot}[")
    w("        group style={group size=3 by 1, horizontal sep=0.6cm},")
    w("        scale only axis, width=0.255\\linewidth, height=3.3cm, ymin=0.25, ymax=0.85,")
    w("        tick label style={font=\\footnotesize}, label style={font=\\footnotesize},")
    w("        title style={font=\\footnotesize, yshift=-1ex},")
    w("        ytick={0.3,0.4,0.5,0.6,0.7,0.8}, ymajorgrids, grid style={black!10},")
    w("        tick align=outside, axis line style={black!40}, axis x line*=bottom, axis y line*=left,")
    w("        every axis plot/.append style={line width=1pt},")
    w("        legend style={font=\\footnotesize, draw=none, legend columns=-1, /tikz/every even column/.append style={column sep=6pt}},")
    w("      ]")
    sty = {"GRPO": "color=accent, mark=*, mark options={solid, fill=accent}",
           "PPO": "color=muted, mark=triangle*, mark options={solid, fill=muted}"}
    hollow = {"GRPO": "color=accent, mark=o, mark options={solid}",
              "PPO": "color=muted, mark=triangle, mark options={solid}"}
    fill = {"GRPO": "accent", "PPO": "muted"}
    # (a)
    w("      \\nextgroupplot[title={(a) RoboTwin, \\pzf}, xlabel={Policy update}, ylabel={Success rate},")
    w("        xmin=-1, xmax=31, xtick={0,9,18,27,30}, xticklabels={0,9,18,,30}, legend to name=curvesleg]")
    for algo in ("GRPO", "PPO"):
        x, m, lo, hi, _, _ = series(rows, "a", algo, "heldout_once")
        w(f"      \\addplot[draw=none, fill={fill[algo]}, fill opacity=0.15, forget plot] coordinates {{{band(x, lo, hi)}}} -- cycle;")
    for algo in ("GRPO", "PPO"):
        x, m, *_ = series(rows, "a", algo, "train_once")
        w(f"      \\addplot[{fill[algo]}, line width=0.5pt, opacity=0.4, forget plot] coordinates {{{coords(x, m)}}};")
    for algo in ("GRPO", "PPO"):
        x, m, *_ = series(rows, "a", algo, "heldout_once")
        w(f"      \\addplot[{sty[algo]}, mark size=1.6pt] coordinates {{{coords(x, m)}}};")
        w(f"      \\addlegendentry{{{algo}}}")
    w("      \\addlegendimage{black, line width=1pt}\\addlegendentry{once}")
    w("      \\addlegendimage{black, line width=1pt, dashed}\\addlegendentry{end}")
    w("      \\addlegendimage{black, line width=0.5pt, opacity=0.4}\\addlegendentry{training rollouts (once)}")
    w("      \\addlegendimage{black, line width=0.8pt, densely dotted}\\addlegendentry{frozen base}")
    w(f"      \\addplot[black, line width=0.8pt, densely dotted, domain=-1:31, samples=2, forget plot] {{{bo:.4f}}};")
    # (b)
    w("      \\nextgroupplot[title={(b) ManiSkill, \\pzf}, xlabel={Environment steps (M)},")
    w("        xmin=-0.01, xmax=0.30, xtick={0,0.1,0.2,0.3}, xticklabel style={/pgf/number format/fixed}]")
    for algo in ("GRPO", "PPO"):
        for metric in ("heldout_once", "heldout_end"):
            x, m, lo, hi, _, _ = series(rows, "b", algo, metric)
            w(f"      \\addplot[draw=none, fill={fill[algo]}, fill opacity=0.12, forget plot] coordinates {{{band(x, lo, hi, 1e-6)}}} -- cycle;")
    for algo in ("GRPO", "PPO"):
        x, m, *_ = series(rows, "b", algo, "heldout_once")
        w(f"      \\addplot[{sty[algo]}, mark size=1.6pt, forget plot] coordinates {{{coords(x, m, 1e-6)}}};")
        x, m, *_ = series(rows, "b", algo, "heldout_end")
        w(f"      \\addplot[{hollow[algo]}, dashed, mark size=1.6pt, forget plot] coordinates {{{coords(x, m, 1e-6)}}};")
    for v in (mo, me):
        w(f"      \\addplot[black, line width=0.8pt, densely dotted, domain=-0.01:0.30, samples=2, forget plot] {{{v:.4f}}};")
    # (c)
    w("      \\nextgroupplot[title={(c) RoboTwin GRPO, $\\log\\sigma$}, xlabel={Policy update},")
    w("        xmin=-1, xmax=31, xtick={0,9,18,27,30}, xticklabels={0,9,18,,30},")
    w("        legend pos=south east, legend columns=1, legend style={font=\\footnotesize, draw=none, fill=none, row sep=-2pt},")
    w("        legend cell align=left, legend image post style={line width=1pt}]")
    for cond, shade in (("-2.5", 35), ("-1.5", 65), ("-0.5", 100)):
        x, m, *_ = series(rows, "c", f"logsig {cond}", "heldout_once")
        col = f"accent!{shade}" if shade < 100 else "accent"
        w(f"      \\addplot[color={col}, mark=*, mark options={{fill={col}}}, mark size=1.6pt] coordinates {{{coords(x, m)}}};")
        w(f"      \\addlegendentry{{${cond}$}}")
    w(f"      \\addplot[black, line width=0.8pt, densely dotted, domain=-1:31, samples=2, forget plot] {{{bo:.4f}}};")
    w("    \\end{groupplot}")
    w("  \\end{tikzpicture}")
    w("  \\\\[2pt]\\ref{curvesleg}")
    cap = ("Held-out success during training. Lines join measured points only, shaded bands span the three seeds "
           "(min to max) and lines show the seed mean. "
           "(a) RoboTwin \\task{adjust\\_bottle} with domain randomization and a \\pzf{} base. Points are once success on "
           "the same 128 held-out episodes at updates 0 (frozen base), 9, 18, 27 and 30, and thin lines are the success "
           "of the 64 training rollouts of each update with residual noise on. "
           "(b) ManiSkill PutOnPlate with a \\pzf{} base. Solid lines with filled markers are once success and dashed "
           "lines with open markers are end success. In-training points use 128 episodes every 11 updates and the last "
           "point uses 256 episodes (128 episodes with two noise draws). End success peaks near 0.1M steps and then falls "
           "below the base while once success stays above it. "
           "(c) GRPO on RoboTwin with three exploration scales, two seeds each (seeds 0 and 1), seed mean only. "
           "Dotted black lines mark the frozen base.")
    w(f"  \\caption{{{cap}}}")
    w("  \\label{fig:curves}")
    w("\\end{figure}")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ consistency with the report tables
def check(rows):
    def final(panel, algo, metric, x):
        v = [r["value"] for r in rows if r["panel"] == panel and r["cond"] == algo and r["metric"] == metric
             and r["update"] == x and "not drawn" not in r["note"]]
        assert len(v) == 3, (panel, algo, metric, len(v))
        return float(np.mean(v))
    fig = {
        "RoboTwin pi05 GRPO 30 once/end": (final("a", "GRPO", "heldout_once", 30), final("a", "GRPO", "heldout_end", 30)),
        "RoboTwin pi05 PPO 30 once/end": (final("a", "PPO", "heldout_once", 30), final("a", "PPO", "heldout_end", 30)),
        "ManiSkill 0.29M GRPO once/end": (final("b", "GRPO", "heldout_once", 66), final("b", "GRPO", "heldout_end", 66)),
        "ManiSkill 0.29M PPO once/end": (final("b", "PPO", "heldout_once", 66), final("b", "PPO", "heldout_end", 66)),
        "RoboTwin base once/end": rt_base()[:2], "ManiSkill B0 once/end": ms_b0()[:2],
    }
    # strings the figure values must reproduce in main.tex (Table 2 = tab:main, Table 6 = tab:grpoppo)
    expect = {
        "RoboTwin pi05 GRPO 30 once/end": ["0.721 / 0.719", "RoboTwin \\pzf, 30 updates & once & 0.721"],
        "RoboTwin pi05 PPO 30 once/end": ["0.742 / 0.740", "& 0.721 & 0.742"],
        "ManiSkill 0.29M GRPO once/end": ["0.712 / 0.512", "& once & 0.712", "& end  & 0.512"],
        "ManiSkill 0.29M PPO once/end": ["0.746 / 0.447", "0.712 & 0.746", "0.512 & 0.447"],
        "RoboTwin base once/end": ["0.492 / 0.469"], "ManiSkill B0 once/end": ["0.574 / 0.543"],
    }
    tex = open(REPORT).read() if os.path.exists(REPORT) else ""
    out = {}
    for k, (o, e) in fig.items():
        s = f"{o:.3f} / {e:.3f}"
        out[k] = dict(once=round(o, 4), end=round(e, 4), rounded=s,
                      table_strings={t: (t in tex) for t in expect[k]},
                      rounded_matches_table=any(s == t for t in expect[k]) or s in tex)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/outputs/StochRL/t075")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = collect()
    keys = ["panel", "cond", "seed", "run", "x", "x_kind", "update", "metric", "value", "n_episodes", "note"]
    with open(os.path.join(a.out, "curves_data.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (round(r[k], 6) if k == "value" else r[k]) for k in keys})
    plot(rows, a.out)
    open(os.path.join(a.out, "curves_pgfplots.tex"), "w").write(pgf(rows))
    chk = check(rows)
    json.dump(chk, open(os.path.join(a.out, "curves_check.json"), "w"), indent=1)
    for k, v in chk.items():
        print(k, v)
    for p, c in (("a", "GRPO"), ("a", "PPO")):
        for met in ("heldout_once", "train_once"):
            x, m, lo, hi, V, ups = series(rows, p, c, met)
            print(p, c, met, ups if met != "train_once" else "1-30", np.round(m, 3).tolist() if met != "train_once" else round(float(m.mean()), 4))
    for c in ("GRPO", "PPO"):
        for met in ("heldout_once", "heldout_end"):
            x, m, lo, hi, V, ups = series(rows, "b", c, met)
            print("b", c, met, ups, np.round(m, 3).tolist())
    for c in SIG:
        x, m, lo, hi, V, ups = series(rows, "c", f"logsig {c}", "heldout_once")
        print("c", c, ups, np.round(m, 3).tolist(), "per-seed@30", V[-1].round(4).tolist())


if __name__ == "__main__":
    main()
