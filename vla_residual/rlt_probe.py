"""T042 stage-1 quality check (CPU): linear probes z_rl vs VLM17 image-token mean (T018 protocol).

Standardizer + ridge probe fit on TRAIN episodes; ridge alpha chosen on VAL AUC; TEST reported only.
Ridge on {0,1} targets solved on the eigen-path of the standardized train covariance (all alphas at once).
AUROC is pooled over pairs within the same decision index t ("same t"), using repcritic.e03_probe.auc.
Tasks (T017 obs index d = 0..16; flag(d) = success already reached before obs d):
  success_once  : episode success_once from obs d < 16 (all obs; and the pre-success subset flag(d)=False)
  success_end   : episode success_at_end from obs d < 16 (all obs)
  flag_on       : flag(d) from obs d = 1..16 (state after success vs not)
usage: python -m vla_residual.rlt_probe --stage1 /workspace/stochrl_t042/stage1 --out /outputs/StochRL/t042/probe
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from repcritic.e03_probe import auc

ALPHA_C = np.logspace(-4, 3, 15)


def load(stage1, split):
    return dict(np.load(Path(stage1) / f"feats_{split}.npz"))


def ridge_path(Xtr, ytr, Xs):
    """Standardize on train; returns {alpha_c: [scores for each X in Xs]}."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Z = (Xtr - mu) / sd
    N = len(Z)
    ym = ytr.mean()
    w_eig, V = np.linalg.eigh(Z.T @ Z)
    b = V.T @ (Z.T @ (ytr - ym))
    out = {}
    for c in ALPHA_C:
        w = V @ (b / (w_eig + c * N))
        out[c] = [((X - mu) / sd) @ w + ym for X in Xs]
    return out


def probe(D, feat, task):
    rows = {}
    sel, ys = {}, {}
    for s in ("train", "val", "test"):
        d = D[s]["d"]; fl = D[s]["flag"].astype(bool)
        if task == "success_once":
            m = d < 16; y = D[s]["success_once"]
        elif task == "success_once_presuccess":
            m = (d < 16) & ~fl; y = D[s]["success_once"]
        elif task == "success_end":
            m = d < 16; y = D[s]["success_at_end"]
        elif task == "flag_on":
            m = d >= 1; y = fl
        else:
            raise ValueError(task)
        sel[s] = m; ys[s] = y[m].astype(np.float64)
    X = {s: D[s][feat][sel[s]].astype(np.float64) for s in D}
    g = {s: D[s]["d"][sel[s]] for s in D}
    path = ridge_path(X["train"], ys["train"], [X["val"], X["test"]])
    val_auc = {c: auc(v[0], ys["val"], g["val"]) for c, v in path.items()}
    best = max(val_auc, key=lambda c: (np.nan_to_num(val_auc[c], nan=-1), -c))
    sv, st = path[best]
    rows = dict(task=task, feat=feat, alpha_c=float(best), n_train=int(len(ys["train"])),
                n_test=int(len(ys["test"])), pos_rate_test=float(ys["test"].mean()),
                val_auc_same_t=float(val_auc[best]), test_auc_same_t=float(auc(st, ys["test"], g["test"])),
                test_auc_pooled=float(auc(st, ys["test"])))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", default="/workspace/stochrl_t042/stage1")
    ap.add_argument("--out", default="/outputs/StochRL/t042/probe")
    a = ap.parse_args()
    D = {s: load(a.stage1, s) for s in ("train", "val", "test")}
    res = []
    for task in ("success_once", "success_once_presuccess", "success_end", "flag_on"):
        for feat in ("z_rl", "vlm17"):
            r = probe(D, feat, task)
            res.append(r)
            print(json.dumps(r), flush=True)
    # z_rl distribution (raw) per split + collapse indicators
    st = {}
    mu, sd = D["train"]["z_rl"].mean(0), D["train"]["z_rl"].std(0)
    for s in D:
        z = D[s]["z_rl"]
        zs = (z - mu) / np.maximum(sd, 1e-6)
        c = z - z.mean(0)
        ev = np.linalg.svd(c, compute_uv=False) ** 2
        ev /= ev.sum()
        cos = (z / np.linalg.norm(z, axis=1, keepdims=True))
        idx = np.random.default_rng(0).choice(len(z), min(500, len(z)), replace=False)
        cc = cos[idx] @ cos[idx].T
        st[s] = dict(n=int(len(z)), raw_dim_std_median=float(np.median(z.std(0))), raw_dim_std_min=float(z.std(0).min()),
                     raw_norm_mean=float(np.linalg.norm(z, axis=1).mean()),
                     between_obs_std_over_norm=float(np.linalg.norm(z.std(0)) / np.linalg.norm(z, axis=1).mean()),
                     mean_pairwise_cos=float(cc[np.triu_indices(len(idx), 1)].mean()),
                     eff_rank_participation=float(1 / (ev ** 2).sum()), top1_var=float(ev[0]),
                     top10_var=float(ev[:10].sum()), std_frac_clipped_5=float((np.abs(zs) > 5).mean()),
                     vlm17_eff_rank=None)
        c2 = D[s]["vlm17"] - D[s]["vlm17"].mean(0)
        e2 = np.linalg.svd(c2, compute_uv=False) ** 2
        e2 /= e2.sum()
        st[s]["vlm17_eff_rank"] = float(1 / (e2 ** 2).sum())
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "probe.json").write_text(json.dumps(dict(probes=res, z_stats=st), indent=1))
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
