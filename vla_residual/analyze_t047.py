"""T047: aggregate OOD eval jsons -> ood_results.csv, paired-vs-B0 bootstrap CIs, category means, ood_heatmap.png,
summary tables (markdown) for summary_ko.md.  CPU only.
usage: python -m vla_residual.analyze_t047 --raw /outputs/StochRL/t047/raw --out /outputs/StochRL/t047
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ENVS = [  # (env id, obj_set, short, category)
    ("PutOnPlateInScene25Main-v3", "train", "ID", "ID"),
    ("PutOnPlateInScene25VisionImage-v1", "test", "VisImage", "Vision"),
    ("PutOnPlateInScene25VisionTexture05-v1", "test", "VisTex05", "Vision"),
    ("PutOnPlateInScene25VisionWhole05-v1", "test", "VisWhole05", "Vision"),
    ("PutOnPlateInScene25Carrot-v1", "test", "Carrot", "Semantic"),
    ("PutOnPlateInScene25Plate-v1", "test", "Plate", "Semantic"),
    ("PutOnPlateInScene25Instruct-v1", "test", "Instruct", "Semantic"),
    ("PutOnPlateInScene25Position-v1", "test", "Position", "Execution"),
    ("PutOnPlateInScene25EEPose-v1", "test", "EEPose", "Execution"),
]
CATS = ["ID", "Vision", "Semantic", "Execution"]
POLS = [("b0", "B0", None), ("grpo-s0", "GRPO", 0), ("grpo-s1", "GRPO", 1), ("grpo-s2", "GRPO", 2),
        ("ppo-s0", "PPO", 0), ("ppo-hold-s0", "PPO-hold", 0), ("e0-s0", "E0(GRPO,VLA feat 0)", 0)]
METRICS = ["success_once", "success_at_end"]
NB = 10000


def load(raw):
    R = {}
    for f in raw.glob("*__*__*.json"):
        if f.name.endswith("__envinfo.json"):
            continue
        d = json.loads(f.read_text())
        R[(d["env"], d["policy"])] = d
    return R


def vec(d, m):
    e = sorted(d["episodes"], key=lambda r: r["eid"])
    return np.array([r["eid"] for r in e]), np.array([float(r[m]) for r in e])


def boot_ci(diff_mat, rng):
    """diff_mat [n_ep] or [n_seed, n_ep] paired diffs; episode bootstrap (same resample for every seed)."""
    D = np.atleast_2d(diff_mat)
    n = D.shape[1]
    idx = rng.integers(0, n, size=(NB, n))
    bs = D[:, idx].mean(-1).mean(0)
    return float(D.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="/outputs/StochRL/t047/raw")
    ap.add_argument("--out", default="/outputs/StochRL/t047")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    R = load(raw)
    rng = np.random.default_rng(47)
    envs = [e for e in ENVS if (e[0], "b0") in R]
    # ---- csv
    with open(out / "ood_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "group", "env", "short", "category", "obj_set", "seed", "once", "end", "n"])
        for env, os_, short, cat in envs:
            for p, grp, seed in POLS:
                if (env, p) in R:
                    d = R[(env, p)]
                    w.writerow([p, grp, env, short, cat, os_, "" if seed is None else seed,
                                f"{d['success_once']:.4f}", f"{d['success_at_end']:.4f}", d["n"]])
    # ---- per env x group: mean, paired diff vs B0 with CI
    groups = [("B0", ["b0"]), ("GRPO", ["grpo-s0", "grpo-s1", "grpo-s2"]), ("PPO", ["ppo-s0"]),
              ("PPO-hold", ["ppo-hold-s0"]), ("E0", ["e0-s0"])]
    rows = []
    for env, os_, short, cat in envs:
        for m in METRICS:
            eb, vb = vec(R[(env, "b0")], m)
            for g, members in groups:
                mem = [p for p in members if (env, p) in R]
                if not mem:
                    continue
                vs = []
                for p in mem:
                    ep, v = vec(R[(env, p)], m)
                    assert (ep == eb).all(), f"episode ids differ for {env} {p}"
                    vs.append(v)
                V = np.stack(vs)
                seed_means = V.mean(1)
                dm, lo, hi = boot_ci(V - vb[None], rng)
                rows.append(dict(env=env, short=short, cat=cat, metric=m, group=g, n_seed=len(mem),
                                 mean=float(seed_means.mean()), smin=float(seed_means.min()),
                                 smax=float(seed_means.max()), d=dm, lo=lo, hi=hi,
                                 wins=int(((V - vb) > 0).sum()), losses=int(((V - vb) < 0).sum())))
    (out / "ood_paired.json").write_text(json.dumps(rows, indent=1))
    get = {(r["short"], r["metric"], r["group"]): r for r in rows}
    # ---- category means (mean over envs of the group mean) + relative drop vs ID
    cat_rows = []
    for m in METRICS:
        for g, _ in groups:
            idr = get.get(("ID", m, g))
            for c in CATS:
                ss = [e[2] for e in envs if e[3] == c and (e[2], m, g) in get]
                if not ss:
                    continue
                mean = float(np.mean([get[(s, m, g)]["mean"] for s in ss]))
                dd = float(np.mean([get[(s, m, g)]["d"] for s in ss]))
                # CI of the category-mean paired diff: bootstrap episodes jointly per env
                rel = (mean - idr["mean"]) / idr["mean"] if idr and c != "ID" else None
                cat_rows.append(dict(metric=m, group=g, cat=c, n_env=len(ss), mean=mean, d_vs_b0=dd, rel_vs_id=rel))
    (out / "ood_category.json").write_text(json.dumps(cat_rows, indent=1))
    # ---- markdown tables
    md = []
    gl = [g for g, _ in groups if any(r["group"] == g for r in rows)]
    for m in METRICS:
        md.append(f"\n#### {m} (정책 평균; GRPO는 3 seed 평균 [seed 범위]; 괄호 = B0 대비 paired 차이 [95% episode bootstrap CI])\n")
        md.append("| env | 범주 | " + " | ".join(gl) + " |")
        md.append("|---|---|" + "---|" * len(gl))
        for env, os_, short, cat in envs:
            cells = []
            for g in gl:
                r = get.get((short, m, g))
                if r is None:
                    cells.append("—"); continue
                s = f"{r['mean']:.3f}"
                if r["n_seed"] > 1:
                    s += f" [{r['smin']:.2f}–{r['smax']:.2f}]"
                if g != "B0":
                    star = "*" if (r["lo"] > 0 or r["hi"] < 0) else ""
                    s += f" ({r['d']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}]{star})"
                cells.append(s)
            md.append(f"| {short} | {cat} | " + " | ".join(cells) + " |")
        md.append(f"\n범주 평균 ({m}; 괄호 = B0 대비 평균 차이, ID 대비 상대 변화)\n")
        md.append("| 범주 | " + " | ".join(gl) + " |")
        md.append("|---|" + "---|" * len(gl))
        for c in CATS:
            cells = []
            for g in gl:
                r = next((x for x in cat_rows if x["metric"] == m and x["group"] == g and x["cat"] == c), None)
                if r is None:
                    cells.append("—"); continue
                s = f"{r['mean']:.3f}"
                if g != "B0":
                    s += f" (Δ{r['d_vs_b0']:+.3f})"
                if r["rel_vs_id"] is not None:
                    s += f" rel {100 * r['rel_vs_id']:+.0f}%"
                cells.append(s)
            md.append(f"| {c} | " + " | ".join(cells) + " |")
    (out / "tables_ko.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    # ---- heatmap: rows = groups, cols = envs, value = mean; annotate paired diff
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(15, 0.6 * len(gl) + 2.2), constrained_layout=True)
    for ax, m in zip(axes, METRICS):
        M = np.full((len(gl), len(envs)), np.nan)
        for i, g in enumerate(gl):
            for j, e in enumerate(envs):
                r = get.get((e[2], m, g))
                if r:
                    M[i, j] = r["mean"]
        im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        for i, g in enumerate(gl):
            for j, e in enumerate(envs):
                r = get.get((e[2], m, g))
                if not r:
                    continue
                t = f"{r['mean']:.2f}"
                if g != "B0":
                    t += f"\n{r['d']:+.2f}" + ("*" if (r["lo"] > 0 or r["hi"] < 0) else "")
                ax.text(j, i, t, ha="center", va="center", fontsize=7.5,
                        color="black" if r["mean"] > 0.55 else "white")
        ax.set_xticks(range(len(envs)), [f"{e[2]}\n({e[3]})" for e in envs], fontsize=7.5)
        ax.set_yticks(range(len(gl)), gl)
        ax.set_title(f"{m}  (cell: mean; 2nd line: paired diff vs B0, * = 95% CI excludes 0)", fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.savefig(out / "ood_heatmap.png", dpi=150)


if __name__ == "__main__":
    main()
