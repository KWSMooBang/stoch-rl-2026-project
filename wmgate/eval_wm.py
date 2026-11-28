"""T043 WM / V_phi / r_hat evaluation (plan sec. 2-4).

  python -m wmgate.eval_wm --out /outputs/StochRL/t043
-> wm_eval.csv, v_eval.json, rhat_eval.json, wm_select.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pointbiserialr, rankdata

from wmgate.data import BI, NC, SL
from wmgate.models import GAMMA, ROOT, VNet, WM, load_params, r_hat
from wmgate.train import load

HS = (1, 2, 4)
NBOOT = 2000


def auc(y, s):
    y = np.asarray(y, bool); r = rankdata(s)
    npos, nneg = y.sum(), (~y).sum()
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def load_ens(kind, fold, seeds=range(5)):
    st = np.load(ROOT / "stats.npz")
    out = []
    for s in seeds:
        m = (VNet(st) if kind == "v" else WM(st))
        m.load_state_dict(torch.load(ROOT / "models" / f"{kind}_f{fold}_s{s}.pt"))
        out.append(m.eval())
    return out


def phase_bins(S):
    """Per (episode, d) transition d->d+1 bin, priority grasp > placed > transport > lost > approach."""
    g = S["bin"][..., BI["grasp"]] > 0.5  # [E,17]
    on = S["bin"][..., BI["on_target"]] > 0.5
    ph = S["phase"]
    E = len(g)
    out = np.empty((E, 16), dtype=object)
    for e in range(E):
        ch = np.r_[False, g[e, 1:] != g[e, :-1]]  # ch[d]: change d-1 -> d
        for d in range(16):
            gw = ch[d] or ch[d + 1] or (d + 2 <= 16 and ch[d + 2]) or ph[e, d] == "grasp_contact"
            if gw:
                out[e, d] = "grasp"
            elif ph[e, d] == "placed" or on[e, d + 1]:
                out[e, d] = "placed"
            elif ph[e, d] == "transport":
                out[e, d] = "transport"
            elif ph[e, d] == "post_grasp_lost":
                out[e, d] = "lost"
            else:
                out[e, d] = "approach"
    return out


class Linear:
    def __init__(self, S, tm, lam=1.0):
        c, b, a = S["cont"][tm], S["bin"][tm], S["act"][tm]
        X = np.concatenate([c[:, :16], b[:, :16], a], -1).reshape(-1, NC + 5 + 35)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Xn = np.c_[(X - self.mu) / self.sd, np.ones(len(X))]
        Y = np.concatenate([(c[:, 1:] - c[:, :16]), b[:, 1:]], -1).reshape(-1, NC + 5)
        self.W = np.linalg.solve(Xn.T @ Xn + lam * np.eye(Xn.shape[1]), Xn.T @ Y)

    def __call__(self, c, b, a):
        X = np.c_[(np.concatenate([c, b, a], -1) - self.mu) / self.sd, np.ones(len(c))]
        Y = X @ self.W
        return c + Y[:, :NC], np.clip(Y[:, NC:], 0, 1)


def rollout(model, kind, c0, b0, acts):
    """acts [B,k,35] -> list of (c, b) after each step."""
    out = []
    c, b = c0, b0
    for k in range(acts.shape[1]):
        if kind == "persist":
            pass
        elif kind == "linear":
            c, b = model(c, b, acts[:, k])
        else:  # ensemble list
            with torch.no_grad():
                T = lambda x: torch.as_tensor(x, dtype=torch.float32)  # noqa: E731
                cs, bs = [], []
                for m in model:
                    cn, lg = m(T(c), T(b), T(acts[:, k]))
                    cs.append(cn.numpy()); bs.append(torch.sigmoid(lg).numpy())
                c, b = np.mean(cs, 0), np.mean(bs, 0)
        out.append((c, b))
    return out


def errors(S, mask_ep, model, kind, sd):
    """Rows: (ep_idx, d, h, nmse, obj_cm, grip_cm, grasp_acc) for every start d with d+h <= 16."""
    rows = []
    E = np.where(mask_ep)[0]
    for h in HS:
        ds = np.arange(0, 17 - h)
        ei, di = np.repeat(E, len(ds)), np.tile(ds, len(E))
        c0, b0 = S["cont"][ei, di], S["bin"][ei, di]
        acts = np.stack([S["act"][ei, di + k] for k in range(h)], 1)
        c, b = rollout(model, kind, c0, b0, acts)[-1]
        ct, bt = S["cont"][ei, di + h], S["bin"][ei, di + h]
        nm = (((c - ct) / sd) ** 2).mean(1)
        oc = np.linalg.norm(c[:, SL["obj_p"]] - ct[:, SL["obj_p"]], axis=1) * 100
        gc = np.linalg.norm(c[:, SL["grip_p"]] - ct[:, SL["grip_p"]], axis=1) * 100
        ga = ((b[:, BI["grasp"]] > 0.5) == (bt[:, BI["grasp"]] > 0.5)).astype(float)
        rows.append(pd.DataFrame(dict(ep=ei, d=di, h=h, nmse=nm, obj_cm=oc, grip_cm=gc, grasp_acc=ga)))
    return pd.concat(rows)


def boot_mean_diff(df_a, df_b, col, nb=NBOOT, seed=0):
    """Episode bootstrap of mean(a) - mean(b) on identical rows (paired)."""
    a = df_a.groupby("ep")[col].agg(["sum", "count"]); b = df_b.groupby("ep")[col].agg(["sum", "count"])
    eps = a.index.values
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(nb):
        s = rng.choice(len(eps), len(eps))
        out.append(a["sum"].values[s].sum() / a["count"].values[s].sum() - b["sum"].values[s].sum() / b["count"].values[s].sum())
    return np.percentile(out, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/outputs/StochRL/t043")
    ap.add_argument("--fold", type=int, default=0, help="fold whose ensemble is used for val/test tables")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    S = load()
    PB = phase_bins(S)
    tr = (S["split"] == "train") & (S["fold"] != a.fold)
    sd = S["cont"][S["split"] == "train"].reshape(-1, NC).std(0) + 1e-6
    models = {"WM_1S": load_ens("wm_1S", a.fold), "WM_AR4": load_ens("wm_AR4", a.fold), "linear": Linear(S, tr), "persist": None}
    kinds = {"WM_1S": "ens", "WM_AR4": "ens", "linear": "linear", "persist": "persist"}
    res = {}
    for sp in ("val", "test"):
        for nm, m in models.items():
            df = errors(S, S["split"] == sp, m, kinds[nm], sd)
            df["phase"] = PB[df.ep.values, df.d.values]
            res[(sp, nm)] = df
    # variant selection on val: mean over h of nmse
    sel = {nm: float(np.mean([res[("val", nm)].query("h == @h").nmse.mean() for h in HS])) for nm in ("WM_1S", "WM_AR4")}
    best = min(sel, key=sel.get)
    (out / "wm_select.json").write_text(json.dumps(dict(val_mean_nmse=sel, selected=best), indent=1))
    print("selection", sel, "->", best)
    rows = []
    for sp in ("val", "test"):
        for nm in models:
            df = res[(sp, nm)]
            for h in HS:
                for ph in ["all", "approach", "grasp", "transport", "lost", "placed"]:
                    x = df[(df.h == h) & ((df.phase == ph) if ph != "all" else True)]
                    rows.append(dict(split=sp, model=nm, h=h, phase=ph, n=len(x), nmse=x.nmse.mean(), obj_cm=x.obj_cm.mean(),
                                     grip_cm=x.grip_cm.mean(), grasp_acc=x.grasp_acc.mean()))
    # paired test differences WM(selected) - baselines, per phase, h
    for h in HS:
        for ph in ["all", "approach", "grasp", "transport", "lost", "placed"]:
            f = lambda d: d[(d.h == h) & ((d.phase == ph) if ph != "all" else True)]  # noqa: E731
            w = f(res[("test", best)])
            for base in ("persist", "linear"):
                bdf = f(res[("test", base)])
                lo, hi = boot_mean_diff(w, bdf, "nmse")
                rows.append(dict(split="test", model=f"{best}-{base}", h=h, phase=ph, n=len(w),
                                 nmse=w.nmse.mean() - bdf.nmse.mean(), ci_lo=lo, ci_hi=hi))
            # vs min(persist, linear) on test (prereg Go condition 3 uses h=1, grasp)
            bb = min(("persist", "linear"), key=lambda k: f(res[("test", k)]).nmse.mean())
            bdf = f(res[("test", bb)])
            lo, hi = boot_mean_diff(w, bdf, "nmse")
            rows.append(dict(split="test", model=f"{best}-minbase({bb})", h=h, phase=ph, n=len(w),
                             nmse=w.nmse.mean() - bdf.nmse.mean(), ci_lo=lo, ci_hi=hi))
    W = pd.DataFrame(rows)
    W.to_csv(out / "wm_eval.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 400):
        print(W[(W.split == "test")].round(4).to_string())

    # ---------------- V_phi (fold-ensemble, test split never trained on)
    T = lambda x: torch.as_tensor(x, dtype=torch.float32)  # noqa: E731
    te = S["split"] == "test"
    X, B, Y, D = [], [], [], []
    for c, b, sc in zip(S["cont"][te], S["bin"][te], S["succ_in_chunk"][te]):
        first = np.where(sc)[0]
        ep_s = len(first) > 0
        for d in range(16):
            if ep_s and d > first[0]:
                break
            X.append(c[d]); B.append(b[d]); Y.append(ep_s); D.append(d)
    X, B, Y, D = np.array(X), np.array(B), np.array(Y), np.array(D)
    vs = []
    with torch.no_grad():
        for f in range(5):
            vs += [torch.sigmoid(m(T(X), T(B))).numpy() for m in load_ens("v", f)]
    V = np.mean(vs, 0)
    num = den = 0.0
    for d in np.unique(D):
        m = D == d
        if Y[m].all() or (~Y[m]).all():
            continue
        w = Y[m].sum() * (~Y[m]).sum(); num += auc(Y[m], V[m]) * w; den += w
    vres = dict(auroc_all=auc(Y, V), auroc_same_dec=num / den, n=len(Y), n_pos=int(Y.sum()),
                t023_vla_vhat=dict(all=0.900, same_t=0.805), t040_V_same_dec=0.735)
    (out / "v_eval.json").write_text(json.dumps(vres, indent=1))
    print("V:", vres)

    # ---------------- r_hat: cumulative r_hat (to first success) vs success, val
    P = load_params()
    va = S["split"] == "val"
    cum, ys = [], []
    for c, b, sc in zip(S["cont"][va], S["bin"][va], S["succ_in_chunk"][va]):
        first = np.where(sc)[0]
        end = first[0] + 1 if len(first) else 16
        r = r_hat(T(c[1:end + 1]), T(b[1:end + 1, BI["grasp"]]), P).numpy()  # reward of next states s_{d+1}
        cum.append(r.sum()); ys.append(len(first) > 0)
    cum, ys = np.array(cum), np.array(ys)
    # also mean per-decision r_hat (length-invariant)
    rr = dict(val_auroc_cum=auc(ys, cum), val_pointbiserial_cum=float(pointbiserialr(ys, cum)[0]), n_ep=int(len(ys)),
              params=P)
    # surrogate success vs on_target (train/val states)
    for sp in ("train", "val"):
        m = S["split"] == sp
        c = S["cont"][m].reshape(-1, NC); b = S["bin"][m].reshape(-1, 5)
        _, parts = r_hat(T(c), T(b[:, BI["grasp"]]), P, parts=True)
        su = parts["succ"].numpy() > 0.5; on = b[:, BI["on_target"]] > 0.5
        rr[f"surrogate_vs_on_target_{sp}"] = dict(precision=float((su & on).sum() / max(su.sum(), 1)),
                                                  recall=float((su & on).sum() / max(on.sum(), 1)))
    (out / "rhat_eval.json").write_text(json.dumps(rr, indent=1))
    print("r_hat:", rr)


if __name__ == "__main__":
    main()
