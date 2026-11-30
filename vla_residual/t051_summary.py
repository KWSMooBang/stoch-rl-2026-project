"""T051: 3-seed summary of the T050 final residual GRPO / PPO runs (CPU only).

Inputs
- T050 runs: $RUNS/<run>/metrics.json (final_256.episodes = last checkpoint, 128 held-out eids x pi0.5 noise rep 0/1;
  eval_curve = B0 rep0 point at update 0 + in-training evals at 11..66; train_per_update; aulc_*).
- B0: /outputs/StochRL/t050/b0/rep{0,1}/eval_episodes.jsonl (256 episodes, same eids / noise reps).
- Old ~0.12M-step runs (T022/T030, 27 updates): metrics.json final_eval_episodes (128 eids, rep 0 noise only),
  old B0 = /outputs/StochRL/t022/val/b0.json (128, rep 0).
- GPU-h: /outputs/StochRL/results.tsv column gpu_h.

Statistics
- Seed value = mean over the run's (eid, rep) episodes. Condition value = mean over seeds; seed SD = ddof 1.
- CI: two-stage bootstrap (T032 analyze_t032.py): each replicate resamples seeds with replacement within each
  condition and resamples the 128 eids with replacement once, shared by all runs and B0 (keeps the eid pairing;
  both noise reps of a sampled eid come along). Percentile 95 %, 10000 replicates.
- Preservation / recovery / regression (T032 definitions), base = B0 outcome of the same (eid, rep):
    preservation = P(res success | B0 success), recovery = P(res success | B0 failure), regression = 1 - preservation.
  Computed per seed, then averaged; same two-stage bootstrap.
- drop_cond = P(not success_at_end | success_once) (T033).

  python vla_residual/t051_summary.py --out /outputs/StochRL/t051
"""
import argparse
import csv
import json
import os

import numpy as np

RUNS = "/outputs/StochRL/runs"
B0_DIR = "/outputs/StochRL/t050/b0"
OLD_B0 = "/outputs/StochRL/t022/val/b0.json"
RESULTS = "/outputs/StochRL/results.tsv"
NEW = {"GRPO": ["t050-grpo-s0", "t050-grpo-s1-r1", "t050-grpo-s2-r1"],
       "PPO": ["t050-ppo-s0-r2", "t050-ppo-s1-r1", "t050-ppo-s2"]}
EXTRA_GPUH = {"t050-ppo-s2": ["t050-ppo-s2-fe1"]}  # rep1 re-evaluation (T051)
OLD = {"GRPO": ["t022-grpo-s0", "t030-grpo-s1", "t030-grpo-s2"],
       "PPO": ["t022-ppo-s0", "t022-ppo-s1", "t030-ppo-s2"]}
KEYS = {"once": "success_once", "end": "success_at_end"}
ALGOS = ["GRPO", "PPO"]


def jl(p):
    return [json.loads(x) for x in open(p) if x.strip()]


def gpu_h():
    out = {}
    with open(RESULTS) as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) > 4 and row[0] != "run_id":
                try:
                    out[row[0]] = float(row[4])
                except ValueError:
                    pass
    return out


def pct(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [np.nan, np.nan]


def rates(res, base):
    """res, base: [..., n_ep] bool (last axis episodes). Returns dict of arrays over leading axes."""
    nb = base.sum(-1)
    nf = (~base).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        pres = (res & base).sum(-1) / nb
        rec = (res & ~base).sum(-1) / nf
    return dict(success=res.mean(-1), preservation=pres, recovery=rec, regression=1 - pres)


def drop_cond(o, e):
    with np.errstate(invalid="ignore", divide="ignore"):
        return (o & ~e).sum(-1) / o.sum(-1)


class Cube:
    """Episodes as arrays [n_seed, n_eid, n_rep] for once / end, eids in a fixed shared order."""

    def __init__(self, per_run, eids, reps):
        self.o = np.array([[[r[(e, k)][0] for k in reps] for e in eids] for r in per_run], bool)
        self.e = np.array([[[r[(e, k)][1] for k in reps] for e in eids] for r in per_run], bool)

    def get(self, tag):
        return self.o if tag == "once" else self.e


def flat(x):  # [..., n_eid, n_rep] -> [..., n_eid*n_rep]
    return x.reshape(*x.shape[:-2], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/outputs/StochRL/t051")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    G = gpu_h()

    # ---------------- load
    b0 = {}
    for r in (0, 1):
        for x in jl(os.path.join(B0_DIR, f"rep{r}", "eval_episodes.jsonl")):
            b0[(x["eid"], r)] = (bool(x["success_once"]), bool(x["success_at_end"]))
    M = {c: [json.load(open(os.path.join(RUNS, r, "metrics.json"))) for r in ids] for c, ids in NEW.items()}
    fin = {c: [{(e["eid"], e["rep"]): (bool(e["success_once"]), bool(e["success_at_end"])) for e in m["final_256"]["episodes"]}
               for m in ms] for c, ms in M.items()}
    for c, rs in fin.items():
        for rid, r in zip(NEW[c], rs):
            assert len(r) == 256, f"{rid}: final_256 has {len(r)} episodes (need 256; run ppo-s2 rep1 fix first)"
    eids = sorted({k[0] for k in b0})
    reps = [0, 1]
    B = Cube([b0], eids, reps)
    C = {c: Cube(fin[c], eids, reps) for c in ALGOS}
    n = len(eids)

    # bootstrap indices, shared by everything
    EI = rng.integers(0, n, (a.n_boot, n))
    SI = {c: rng.integers(0, 3, (a.n_boot, 3)) for c in ALGOS}

    out = dict(runs=NEW, b0_dir=B0_DIR, n_eids=n, reps=reps, n_boot=a.n_boot)
    csv_rows = []

    def add(table, cond, metric, tag, **kw):
        csv_rows.append(dict(table=table, cond=cond, metric=metric, tag=tag, **kw))

    # ---------------- table 1: final_256 success, diffs vs B0, GRPO - PPO
    T1 = {}
    for tag in KEYS:
        bse = flat(B.get(tag))[0]  # [256]
        bboot = np.array([B.get(tag)[0][ei].mean() for ei in EI])
        T1.setdefault("B0", {})[tag] = dict(mean=float(bse.mean()), ci95=pct(bboot), per_seed=[float(bse.mean())])
        add("T1", "B0", "success", tag, mean=bse.mean(), ci_lo=pct(bboot)[0], ci_hi=pct(bboot)[1])
        boots = {}
        for c in ALGOS:
            X = C[c].get(tag)  # [3, n, 2]
            ps = X.reshape(3, -1).mean(1)
            # replicate: seeds resampled, eids resampled -> mean over seeds of per-seed mean
            bs = np.array([X[si][:, ei].mean() for si, ei in zip(SI[c], EI)])
            boots[c] = bs
            d = ps - bse.mean()
            T1.setdefault(c, {})[tag] = dict(per_seed=ps.tolist(), mean=float(ps.mean()), seed_sd=float(ps.std(ddof=1)),
                                             ci95=pct(bs), diff_vs_b0=float(d.mean()), diff_vs_b0_ci95=pct(bs - bboot),
                                             per_seed_diff_vs_b0=d.tolist())
            add("T1", c, "success", tag, mean=ps.mean(), seed_sd=ps.std(ddof=1), s0=ps[0], s1=ps[1], s2=ps[2],
                ci_lo=pct(bs)[0], ci_hi=pct(bs)[1])
            add("T1", c, "diff_vs_B0", tag, mean=d.mean(), ci_lo=pct(bs - bboot)[0], ci_hi=pct(bs - bboot)[1])
        dd = boots["GRPO"] - boots["PPO"]
        T1.setdefault("GRPO-PPO", {})[tag] = dict(diff=T1["GRPO"][tag]["mean"] - T1["PPO"][tag]["mean"], ci95=pct(dd))
        add("T1", "GRPO-PPO", "diff", tag, mean=T1["GRPO-PPO"][tag]["diff"], ci_lo=pct(dd)[0], ci_hi=pct(dd)[1])
    out["table1_final256"] = T1

    # ---------------- table 4: preservation / recovery / regression, drop_cond
    T4 = {}
    for tag in KEYS:
        base = flat(B.get(tag))[0]
        T4.setdefault("B0", {})[tag] = dict(drop_cond=float(drop_cond(flat(B.o)[0], flat(B.e)[0])))
        bs_all = {}
        for c in ALGOS:
            R = flat(C[c].get(tag))
            p = rates(R, base[None])
            dc = drop_cond(flat(C[c].o), flat(C[c].e))
            # bootstrap
            bs = {k: [] for k in ("success", "preservation", "recovery", "regression", "drop_cond")}
            Xo, Xe, Xt, Bt = C[c].o, C[c].e, C[c].get(tag), B.get(tag)[0]
            for si, ei in zip(SI[c], EI):
                rr = rates(flat(Xt[si][:, ei]), flat(Bt[ei])[None])
                for k in rr:
                    bs[k].append(np.nanmean(rr[k]))
                bs["drop_cond"].append(np.nanmean(drop_cond(flat(Xo[si][:, ei]), flat(Xe[si][:, ei]))))
            bs = {k: np.array(v) for k, v in bs.items()}
            bs_all[c] = bs
            T4.setdefault(c, {})[tag] = {k: dict(per_seed=np.asarray(v).tolist(), mean=float(np.mean(v)),
                                                 seed_sd=float(np.std(v, ddof=1)), ci95=pct(bs[k]))
                                         for k, v in dict(p, drop_cond=dc).items()}
            for k, v in dict(p, drop_cond=dc).items():
                if k == "drop_cond" and tag == "end":
                    continue
                add("T4", c, k, tag, mean=np.mean(v), seed_sd=np.std(v, ddof=1), s0=v[0], s1=v[1], s2=v[2],
                    ci_lo=pct(bs[k])[0], ci_hi=pct(bs[k])[1])
        T4.setdefault("GRPO-PPO", {})[tag] = {k: dict(diff=T4["GRPO"][tag][k]["mean"] - T4["PPO"][tag][k]["mean"],
                                                      ci95=pct(bs_all["GRPO"][k] - bs_all["PPO"][k]))
                                              for k in bs_all["GRPO"]}
        for k, v in T4["GRPO-PPO"][tag].items():
            if not (k == "drop_cond" and tag == "end"):
                add("T4", "GRPO-PPO", k, tag, mean=v["diff"], ci_lo=v["ci95"][0], ci_hi=v["ci95"][1])
        add("T4", "B0", "drop_cond", tag, mean=T4["B0"][tag]["drop_cond"]) if tag == "once" else None
    # drop_cond split by B0 outcome (once-success episodes whose B0 episode succeeded at the end / not)
    split = {}
    bo_end = flat(B.e)[0]
    for c in ALGOS:
        o, e = flat(C[c].o), flat(C[c].e)
        with np.errstate(invalid="ignore", divide="ignore"):
            s_ = ((o & ~e) & bo_end).sum(1) / (o & bo_end).sum(1)
            f_ = ((o & ~e) & ~bo_end).sum(1) / (o & ~bo_end).sum(1)
        split[c] = dict(b0_end_success=s_.tolist(), b0_end_failure=f_.tolist(),
                        mean_b0_end_success=float(np.mean(s_)), mean_b0_end_failure=float(np.mean(f_)))
    # noise reference: B0 rep1 judged against B0 rep0 (same eids, only the pi0.5 noise rep changes)
    nref = {}
    for tag in KEYS:
        X = B.get(tag)[0]
        r = rates(X[:, 1], X[:, 0])
        nref[tag] = {k: float(v) for k, v in r.items()}
        for k in ("preservation", "recovery"):
            add("T4", "B0_rep1_vs_rep0", k, tag, mean=r[k])
    T4["noise_ref_b0_rep1_vs_rep0"] = nref
    out["table4_preservation"] = T4
    out["drop_cond_by_b0_end"] = split

    # ---------------- table 2: AULC, env steps, GPU-h, train success by third
    T2 = {}
    for c in ALGOS:
        rows = []
        for rid, m in zip(NEW[c], M[c]):
            g = G.get(rid, np.nan) + sum(G.get(x, 0.0) for x in EXTRA_GPUH.get(rid, []))
            rows.append(dict(run=rid, aulc_once=m["aulc_once"], aulc_end=m["aulc_end"], train_env_steps=m["train_env_steps"],
                             gpu_h=g, train_success_by_third=m["train_success_by_third"],
                             zero_adv_by_third=m.get("zero_adv_group_frac_by_third"),
                             train_time_s=m.get("train_time_s"), peak_vram_mib=m.get("peak_vram_mib_gpu_total")))
        agg = {}
        for k in ("aulc_once", "aulc_end", "train_env_steps", "gpu_h"):
            v = np.array([r[k] for r in rows], float)
            agg[k] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), sum=float(v.sum()))
            add("T2", c, k, "", mean=v.mean(), seed_sd=v.std(ddof=1), s0=v[0], s1=v[1], s2=v[2])
        th = np.array([r["train_success_by_third"] for r in rows], float)
        agg["train_success_by_third"] = dict(mean=th.mean(0).tolist(), sd=th.std(0, ddof=1).tolist())
        for i in range(3):
            add("T2", c, f"train_success_third{i + 1}", "", mean=th[:, i].mean(), seed_sd=th[:, i].std(ddof=1),
                s0=th[0, i], s1=th[1, i], s2=th[2, i])
        if c == "GRPO":
            z = np.array([r["zero_adv_by_third"] for r in rows], float)
            agg["zero_adv_by_third"] = dict(mean=z.mean(0).tolist(), sd=z.std(0, ddof=1).tolist())
        T2[c] = dict(per_run=rows, agg=agg)
    out["table2_learning"] = T2

    # ---------------- table 3: old ~0.12M runs vs new, rep0 128 only
    old_b0 = {e["eid"]: (bool(e["success_once"]), bool(e["success_at_end"])) for e in json.load(open(OLD_B0))["episodes"]}
    T3 = {}
    for c in ALGOS:
        old_runs = []
        for rid in OLD[c]:
            m = json.load(open(os.path.join(RUNS, rid, "metrics.json")))
            old_runs.append(({e["eid"]: (bool(e["success_once"]), bool(e["success_at_end"])) for e in m["final_eval_episodes"]},
                             m.get("train_env_steps"), rid))
        Oc = Cube([{(e, 0): r[e] for e in eids} for r, _, _ in old_runs], eids, [0])
        Nc = Cube([{(e, 0): r[(e, 0)] for e in eids} for r in fin[c]], eids, [0])
        T3[c] = {}
        for tag in KEYS:
            ov = Oc.get(tag).reshape(3, -1).mean(1)
            nv = Nc.get(tag).reshape(3, -1).mean(1)
            bo = np.array([Oc.get(tag)[si][:, ei].mean() for si, ei in zip(SI[c], EI)])
            SI2 = rng.integers(0, 3, (a.n_boot, 3))
            bn = np.array([Nc.get(tag)[si][:, ei].mean() for si, ei in zip(SI2, EI)])
            T3[c][tag] = dict(old_runs=[r for _, _, r in old_runs], old_per_seed=ov.tolist(), old_mean=float(ov.mean()),
                              old_sd=float(ov.std(ddof=1)), new_per_seed=nv.tolist(), new_mean=float(nv.mean()),
                              new_sd=float(nv.std(ddof=1)), new_minus_old=float(nv.mean() - ov.mean()),
                              new_minus_old_ci95=pct(bn - bo))
            add("T3", c, "rep0_128_old", tag, mean=ov.mean(), seed_sd=ov.std(ddof=1), s0=ov[0], s1=ov[1], s2=ov[2])
            add("T3", c, "rep0_128_new", tag, mean=nv.mean(), seed_sd=nv.std(ddof=1), s0=nv[0], s1=nv[1], s2=nv[2])
            add("T3", c, "new_minus_old", tag, mean=nv.mean() - ov.mean(), ci_lo=pct(bn - bo)[0], ci_hi=pct(bn - bo)[1])
        T3[c]["old_env_steps"] = [s for _, s, _ in old_runs]
    T3["B0_rep0"] = {tag: dict(old=float(np.mean([old_b0[e][i] for e in eids])),
                               new=float(np.mean([b0[(e, 0)][i] for e in eids]))) for i, tag in enumerate(KEYS)}
    for tag in KEYS:
        add("T3", "B0", "rep0_128_old", tag, mean=T3["B0_rep0"][tag]["old"])
        add("T3", "B0", "rep0_128_new", tag, mean=T3["B0_rep0"][tag]["new"])
    out["table3_vs_old"] = T3

    # ---------------- curves
    CV = {}
    for c in ALGOS:
        upd = [p["update"] for p in M[c][0]["eval_curve"]]
        arr = {k: np.array([[p[KEYS[k]] for p in m["eval_curve"]] for m in M[c]]) for k in KEYS}
        steps = np.array([[p["env_steps"] for p in m["eval_curve"]] for m in M[c]], float)
        cur = dict(update=upd, env_steps_mean=steps.mean(0).tolist())
        for k in KEYS:
            mu = arr[k].mean(0)
            ip = int(np.argmax(mu))
            cur[k] = dict(per_seed=arr[k].tolist(), mean=mu.tolist(), min=arr[k].min(0).tolist(), max=arr[k].max(0).tolist(),
                          peak_update=upd[ip], peak_mean=float(mu[ip]), last_mean=float(mu[-1]),
                          last_minus_peak=float(mu[-1] - mu[ip]),
                          per_seed_peak_update=[upd[int(np.argmax(s))] for s in arr[k]],
                          per_seed_last_minus_peak=[float(s[-1] - s.max()) for s in arr[k]])
            for j, u in enumerate(upd):
                add("curve", c, f"update{u}", k, mean=mu[j], s0=arr[k][0, j], s1=arr[k][1, j], s2=arr[k][2, j],
                    env_steps=steps.mean(0)[j])
        CV[c] = cur
    out["curves"] = CV
    json.dump(out, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=float)

    cols = ["table", "cond", "metric", "tag", "mean", "seed_sd", "s0", "s1", "s2", "ci_lo", "ci_hi", "env_steps"]
    with open(os.path.join(a.out, "tables.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in csv_rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    figures(out, b0, fin, eids, a.out)
    print(json.dumps({k: out[k] for k in ("table1_final256",)}, indent=1, default=float)[:4000])


# ---------------- figures
COL = {"GRPO": "#257de0", "PPO": "#f47230", "B0": "#666666"}  # dataviz default categorical slots 1-2, neutral gray


def figures(out, b0, fin, eids, d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
    names = {"once": "success_once (held-out)", "end": "success_at_end (held-out)"}
    T1 = out["table1_final256"]

    def save(fig, name):
        fig.savefig(os.path.join(d, name + ".png"), dpi=200, bbox_inches="tight")
        fig.savefig(os.path.join(d, name + ".pdf"), bbox_inches="tight")
        plt.close(fig)

    # curves
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, k in zip(axs, ("once", "end")):
        for c in ALGOS:
            cv = out["curves"][c]
            x = np.array(cv["env_steps_mean"]) / 1e3
            ax.fill_between(x, cv[k]["min"], cv[k]["max"], color=COL[c], alpha=0.18, linewidth=0)
            ax.plot(x, cv[k]["mean"], color=COL[c], lw=2, marker="o", ms=4, label=f"{c} (3-seed mean, range shaded)")
        b = out["curves"]["GRPO"][k]["mean"][0]
        ax.axhline(T1["B0"][k]["mean"], color=COL["B0"], lw=1.2, ls="--", label=f"B0 final_256 ({T1['B0'][k]['mean']:.3f}; rep0 = update 0 point)")
        ax.set_title(names[k], fontsize=10)
        ax.set_xlabel("training env steps (k)")
    axs[0].set_ylabel("success rate (128 held-out, rep 0)")
    axs[1].legend(loc="lower right", fontsize=8, frameon=False)
    fig.suptitle("T050 residual GRPO vs PPO, in-training eval every 11 updates (update 0 = B0 rep 0)", fontsize=10)
    save(fig, "curves")

    # final dots
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.4), sharey=True)
    for ax, k in zip(axs, ("once", "end")):
        for i, c in enumerate(["B0"] + ALGOS):
            t = T1[c][k]
            ps = t["per_seed"]
            jit = np.linspace(-0.12, 0.12, len(ps)) if len(ps) > 1 else [0]
            ax.scatter(i + np.asarray(jit) - 0.15, ps, s=28, color=COL[c], alpha=0.6, edgecolor="white", linewidth=0.8,
                       zorder=3, label="seed" if (c == "GRPO" and k == "end") else None)
            ax.errorbar(i + 0.15, t["mean"], yerr=[[t["mean"] - t["ci95"][0]], [t["ci95"][1] - t["mean"]]], fmt="D",
                        color=COL[c], ms=7, capsize=4, lw=1.6, zorder=4,
                        label="mean ± 95% CI" if (c == "GRPO" and k == "end") else None)
            ax.annotate(f"{t['mean']:.3f}", (i + 0.28, t["mean"]), fontsize=8, color="#191919", va="center")
        ax.set_xticks(range(3), ["B0", "GRPO", "PPO"])
        ax.set_title(names[k], fontsize=10)
        ax.set_xlim(-0.6, 2.75)
    axs[0].set_ylabel("final_256 success (last ckpt)")
    axs[1].legend(loc="lower left", fontsize=8, frameon=False)
    fig.suptitle("Final checkpoint, 128 eids × 2 noise reps; CI = seed × eid bootstrap (B0: eid bootstrap)", fontsize=9)
    save(fig, "final_dots")

    # preservation / recovery
    T4 = out["table4_preservation"]
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
    for ax, k in zip(axs, ("once", "end")):
        for gi, met in enumerate(("preservation", "recovery")):
            for j, c in enumerate(ALGOS):
                t = T4[c][k][met]
                xc = gi + (j - 0.5) * 0.35
                ax.scatter(xc + np.array([-0.06, 0, 0.06]) - 0.05, t["per_seed"], s=24, color=COL[c], alpha=0.6,
                           edgecolor="white", linewidth=0.8, zorder=3)
                ax.errorbar(xc + 0.07, t["mean"], yerr=[[t["mean"] - t["ci95"][0]], [t["ci95"][1] - t["mean"]]], fmt="D",
                            color=COL[c], ms=6, capsize=3, lw=1.5, zorder=4,
                            label=c if gi == 0 else None)
                ax.annotate(f"{t['mean']:.2f}", (xc + 0.15, t["mean"]), fontsize=7.5, color="#191919", va="center")
            nr = T4["noise_ref_b0_rep1_vs_rep0"][k][met]
            ax.hlines(nr, gi - 0.32, gi + 0.32, color=COL["B0"], ls=":", lw=1.4,
                      label="B0 rep1 vs rep0 (noise-only ref)" if gi == 0 else None)
        ax.set_xticks([0, 1], ["preservation\nP(succ | B0 succ)", "recovery\nP(succ | B0 fail)"])
        ax.set_title(names[k], fontsize=10)
        ax.set_ylim(0, 1)
        ax.set_xlim(-0.5, 1.6)
    axs[0].set_ylabel("rate (final_256, paired with B0 per (eid, rep))")
    axs[0].legend(loc="lower left", fontsize=8, frameon=False, title="dots = seeds, ◆ = mean ± 95% CI", title_fontsize=7.5)
    save(fig, "preservation")


if __name__ == "__main__":
    main()
