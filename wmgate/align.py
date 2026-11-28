"""T043 gradient alignment / same-state ranking / exploitation check (plan sec. 5-7).

  python -m wmgate.align --out /outputs/StochRL/t043 [--variant WM_1S|WM_AR4 (default: wm_select.json)]
-> grad_alignment.csv, ranking.csv, exploit.csv, align_rows.parquet, gate.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from wmgate.data import BI, NC, SL
from wmgate.eval_wm import load_ens
from wmgate.models import GAMMA, ROOT, load_params, r_hat
from wmgate.train import load

NB = 2000
T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731


class J:
    """J(s,a) = r_hat(f(s,a)) + gamma V(f(s,a)), averaged over WM members (and V members) of one fold."""

    def __init__(self, wkind, fold, P):
        self.wm, self.v, self.P = load_ens(wkind, fold), load_ens("v", fold), P

    def from_next(self, c, b, parts=False):
        v = torch.stack([torch.sigmoid(m(c, b)) for m in self.v]).mean(0)
        r = r_hat(c, b[:, BI["grasp"]], self.P)
        if parts:
            return r, GAMMA * v
        return r + GAMMA * v

    def __call__(self, c, b, a, members=False):
        Js, Cs = [], []
        for m in self.wm:
            cn, lg = m(c, b, a)
            Js.append(self.from_next(cn, torch.sigmoid(lg))); Cs.append((cn - m.n.mu) / m.n.sd)
        Js = torch.stack(Js)
        if members:
            return Js, torch.stack(Cs)
        return Js.mean(0)

    def next_mean(self, c, b, a):
        with torch.no_grad():
            cs, bs = zip(*[(cn, torch.sigmoid(lg)) for cn, lg in (m(c, b, a) for m in self.wm)])
        return torch.stack(cs).mean(0), torch.stack(bs).mean(0)


def oracle_next(cn, bn, after, cur_c):
    """Overwrite WM-predicted next state with observed afterK components (plan 5c)."""
    c, b = cn.clone(), bn.clone()
    for i in range(len(c)):
        af = after[i]
        if not np.isnan(af[0]):
            c[i, SL["obj_p"]] = T(af[0:3])
        c[i, SL["grip_p"]] = T(af[3:6])
        for j, k in enumerate(("grasp", "finger_contact", "on_target", "ever_grasped")):
            if not np.isnan(af[6 + j]):
                b[i, BI[k]] = float(af[6 + j])
        c[i, SL["obj_plate_rel"]] = c[i, SL["obj_p"]] - c[i, SL["plate_p"]]
        c[i, SL["grip_obj_rel"]] = c[i, SL["obj_p"]] - c[i, SL["grip_p"]]
    return c, b


def spear(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(spearmanr(x, y).correlation)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/outputs/StochRL/t043")
    ap.add_argument("--variant", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    variant = a.variant or json.loads((out / "wm_select.json").read_text())["selected"]
    wkind = {"WM_1S": "wm_1S", "WM_AR4": "wm_AR4"}[variant]
    P = load_params()
    S = load()
    BR = dict(np.load(ROOT / "branch.npz"))
    n = len(BR["src"])
    eidx = {int(e): i for i, e in enumerate(S["eid"])}
    ci_ = np.array([eidx[int(e)] for e in BR["eid"]])
    C0 = T(S["cont"][ci_, BR["dec"]]); B0 = T(S["bin"][ci_, BR["dec"]]); A = T(BR["A"])
    folds_for = lambda f: list(range(5)) if f < 0 else [int(f)]  # noqa: E731
    Jf = {f: J(wkind, f, P) for f in range(5)}
    # per-row: J(a_c) finite, J_oracle, gradient at the row's own action, ensemble disagreement
    Jc, Jor, G, DIS = np.zeros(n), np.zeros(n), np.zeros((n, 35)), np.zeros(n)
    Jor_r, Jor_v = np.zeros(n), np.zeros(n)  # exploratory decomposition of the oracle
    for f_row in np.unique(BR["fold"]):
        idx = np.where(BR["fold"] == f_row)[0]
        jj, jo, gg, dd, jr, jv = [], [], [], [], [], []
        for f in folds_for(f_row):
            jf = Jf[f]
            a_ = A[idx].clone().requires_grad_(True)
            Js, Cs = jf(C0[idx], B0[idx], a_, members=True)
            gg.append(torch.autograd.grad(Js.mean(0).sum(), a_)[0].numpy())
            jj.append(Js.mean(0).detach().numpy()); dd.append(Cs.std(0).mean(1).detach().numpy())
            cn, bn = jf.next_mean(C0[idx], B0[idx], A[idx])
            co, bo = oracle_next(cn, bn, BR["after"][idx], C0[idx])
            with torch.no_grad():
                jo.append(jf.from_next(co, bo).numpy())
                r_, v_ = jf.from_next(co, bo, parts=True); jr.append(r_.numpy()); jv.append(v_.numpy())
        Jc[idx], Jor[idx], G[idx], DIS[idx] = np.mean(jj, 0), np.mean(jo, 0), np.mean(gg, 0), np.mean(dd, 0)
        Jor_r[idx], Jor_v[idx] = np.mean(jr, 0), np.mean(jv, 0)
    # T040-repro critic predictions (oof per fold, seeds 0/1; T017 test rows: mean over all folds)
    Q = {k: np.zeros(n) for k in ("Qf", "Qa")}; GQ = {k: np.zeros((n, 35)) for k in ("gf", "ga")}
    rp = ROOT / "t040repro"
    have_q = all((rp / f"oof_{f}_s{s}.npz").exists() for f in range(5) for s in (0, 1))
    if have_q:
        for f_row in np.unique(BR["fold"]):
            idx = np.where(BR["fold"] == f_row)[0]
            L = [np.load(rp / f"oof_{f}_s{s}.npz") for f in folds_for(f_row) for s in (0, 1)]
            for k in Q:
                Q[k][idx] = np.mean([o[k][idx] for o in L], 0)
            for k in GQ:
                GQ[k][idx] = np.mean([o[k][idx] for o in L], 0)
    else:
        print("WARNING: T040-repro predictions missing")
    # support distance: RMS (normalized model space) to the nearest train action chunk
    tra = S["act"][S["split"] == "train"].reshape(-1, 35)
    asd = tra.std(0)
    dn = []
    for i in range(0, n, 250):
        d2 = (((BR["A"][i:i + 250, None] - tra[None]) / asd) ** 2).mean(-1)
        dn.append(np.sqrt(d2.min(1)))
    supp = np.concatenate(dn)

    # ---- states and alignment rows
    succ = BR["succ"]; p = np.nanmean(succ, 1); pe = np.nanmean(BR["end"], 1)
    states = []
    rows = []
    for sid in pd.unique(BR["sid"]):
        idx = np.where(BR["sid"] == sid)[0]
        base = idx[(BR["kind"][idx] == "base") | ((BR["src"][idx] == "t017") & (BR["cand"][idx] == 0))][0]
        states.append(dict(sid=sid, src=BR["src"][base], idx=idx, base=base))
        for r in idx:
            if r == base:
                continue
            if BR["src"][r] == "t017":
                dlt = p[r] - p[base]
            else:  # CRN paired
                dlt = float(np.nanmean(succ[r] - succ[base]))
            da = BR["A"][r] - BR["A"][base]
            rows.append(dict(state=len(states) - 1, sid=sid, src=BR["src"][r], kind=BR["kind"][r], name=BR["name"][r],
                             delta=dlt, delta_end=float(np.nanmean(BR["end"][r] - BR["end"][base])) if BR["src"][r] != "t017" else pe[r] - pe[base],
                             s_wm=float(G[base] @ da), fd_wm=Jc[r] - Jc[base], s_oracle=Jor[r] - Jor[base], s_oracle_r=Jor_r[r] - Jor_r[base], s_oracle_v=Jor_v[r] - Jor_v[base],
                             s_t040=float(GQ["gf"][base] @ da), s_t040_ao=float(GQ["ga"][base] @ da),
                             fd_t040=Q["Qf"][r] - Q["Qf"][base],
                             dis_c=DIS[r], dis_base=DIS[base], supp=supp[r], supp_base=supp[base],
                             act_rms=float(np.sqrt((da ** 2).mean()))))
    R = pd.DataFrame(rows)
    R.to_parquet(out / "align_rows.parquet")
    st_rows = {k: np.where(R.state.values == k)[0] for k in range(len(states))}
    METHODS = ["s_wm", "s_t040", "s_t040_ao", "s_oracle", "fd_wm", "fd_t040", "s_oracle_r", "s_oracle_v"]

    def subsets():
        yield "pooled", np.arange(len(states))
        for src in ("t017", "t026", "t031"):
            yield src, np.array([i for i, s in enumerate(states) if s["src"] == src])

    def rho(col, six, kinds=None, ycol="delta"):
        sel = np.concatenate([st_rows[i] for i in six])
        x = R.iloc[sel]
        if kinds is not None:
            x = x[x.kind.isin(kinds)]
        return spear(x[col].values, x[ycol].values)

    out_rows = []
    rng = np.random.default_rng(0)

    def add(subset, six, kinds=None, label=None, ycol="delta"):
        if len(six) == 0:
            return
        bs_idx = [six[rng.integers(0, len(six), len(six))] for _ in range(NB)]
        est = {m: rho(m, six, kinds, ycol) for m in METHODS}
        bs = {m: np.array([rho(m, b, kinds, ycol) for b in bs_idx]) for m in METHODS}
        nr = int(sum(len(st_rows[i]) for i in six)) if kinds is None else int(R.iloc[np.concatenate([st_rows[i] for i in six])].kind.isin(kinds).sum())
        for m in METHODS:
            out_rows.append(dict(subset=label or subset, outcome=ycol, method=m, rho=est[m], ci_lo=np.nanpercentile(bs[m], 2.5),
                                 ci_hi=np.nanpercentile(bs[m], 97.5), n_states=len(six), n_rows=nr))
        for m1, m2 in (("s_wm", "s_t040"), ("s_wm", "s_t040_ao"), ("s_oracle", "s_wm"), ("s_oracle", "s_t040"), ("fd_wm", "fd_t040")):
            d = bs[m1] - bs[m2]
            out_rows.append(dict(subset=label or subset, outcome=ycol, method=f"{m1}-{m2}", rho=est[m1] - est[m2],
                                 ci_lo=np.nanpercentile(d, 2.5), ci_hi=np.nanpercentile(d, 97.5), n_states=len(six), n_rows=nr))

    for nm, six in subsets():
        add(nm, six)
    add("pooled", np.arange(len(states)), ycol="delta_end", label="pooled")
    t031 = np.array([i for i, s in enumerate(states) if s["src"] == "t031"])
    add("t031", t031, kinds=["T1_10cm", "grip_flip"], label="t031_large(T1,grip_flip)")
    add("t031", t031, kinds=["T05_5cm", "yaw"], label="t031_small(T05,yaw)")
    GA = pd.DataFrame(out_rows)
    GA.to_csv(out / "grad_alignment.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 300):
        print(GA.round(4).to_string())

    # ---- same-state ranking (T040 definition): pairwise acc over pairs with different p, base included
    scores = {"WM_J": Jc, "oracle_J": Jor, "T040repro_Q": Q["Qf"], "T040repro_Qa": Q["Qa"]}

    def pair_stats(score, six):
        cs = ns = 0.0
        for k in six:
            idx = states[k]["idx"]
            q, pp = score[idx], p[idx]
            i, j = np.triu_indices(len(q), 1)
            m = pp[i] != pp[j]
            dq, dp = q[i][m] - q[j][m], pp[i][m] - pp[j][m]
            cs += np.where(dq == 0, 0.5, (np.sign(dq) == np.sign(dp)).astype(float)).sum(); ns += m.sum()
        return cs, ns

    PS = {nm: np.array([pair_stats(sc, [k]) for k in range(len(states))]) for nm, sc in scores.items()}
    rk = []
    for nm_s, six in subsets():
        bs_idx = [six[rng.integers(0, len(six), len(six))] for _ in range(NB)]
        acc = lambda X, ix: X[ix, 0].sum() / max(X[ix, 1].sum(), 1e-9)  # noqa: E731
        bsv = {}
        for nm in scores:
            bsv[nm] = np.array([acc(PS[nm], b) for b in bs_idx])
            rk.append(dict(subset=nm_s, method=nm, pairwise_acc=acc(PS[nm], six), ci_lo=np.percentile(bsv[nm], 2.5),
                           ci_hi=np.percentile(bsv[nm], 97.5), n_pairs=int(PS[nm][six, 1].sum()), n_states=len(six)))
        d = bsv["WM_J"] - bsv["T040repro_Q"]
        rk.append(dict(subset=nm_s, method="WM_J-T040repro_Q", pairwise_acc=acc(PS["WM_J"], six) - acc(PS["T040repro_Q"], six),
                       ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5), n_states=len(six)))
    RK = pd.DataFrame(rk)
    RK.to_csv(out / "ranking.csv", index=False)
    print(RK.round(4).to_string())

    # ---- exploitation check: step along g from base (normalized RMS alpha per coordinate)
    ex = []
    bases = np.array([s["base"] for s in states])
    for alpha in (0.02, 0.05):
        for f_row in np.unique(BR["fold"][bases]):
            bi = bases[BR["fold"][bases] == f_row]
            g = T(G[bi]); step = alpha * np.sqrt(35) * g / (g.norm(dim=1, keepdim=True) + 1e-12)
            for f in folds_for(f_row):
                with torch.no_grad():
                    j0, c0 = Jf[f](C0[bi], B0[bi], A[bi], members=True)
                    j1, c1 = Jf[f](C0[bi], B0[bi], A[bi] + step, members=True)
                for k, b_ in enumerate(bi):
                    ex.append(dict(alpha=alpha, src=BR["src"][b_], sid=BR["sid"][b_], fold=f, dJ=float(j1.mean(0)[k] - j0.mean(0)[k]),
                                   dJ_member_sd=float((j1 - j0)[:, k].std()),
                                   dis0=float(c0.std(0)[k].mean()), dis1=float(c1.std(0)[k].mean()),
                                   J0=float(j0.mean(0)[k])))
    EX = pd.DataFrame(ex).groupby(["alpha", "sid", "src"]).mean(numeric_only=True).reset_index()
    exs = EX.groupby(["alpha"]).agg(dJ=("dJ", "mean"), dJ_med=("dJ", "median"), J0=("J0", "mean"), dis0=("dis0", "mean"),
                                    dis1=("dis1", "mean"), frac_dJ_pos=("dJ", lambda x: float((x > 0).mean())),
                                    n=("dJ", "size")).reset_index()
    exs["dis_ratio"] = exs.dis1 / exs.dis0
    exs.to_csv(out / "exploit.csv", index=False)
    print(exs.round(4).to_string())
    # disagreement vs action size among real candidates
    print("corr(dis_c - dis_base, act_rms):", spear(R.dis_c - R.dis_base, R.act_rms), " supp by kind:\n",
          R.groupby(["src", "kind"])[["supp", "act_rms", "dis_c"]].median().round(3))
    R.groupby(["src", "kind"])[["supp", "supp_base", "act_rms", "dis_c", "dis_base"]].median().to_csv(out / "support_by_kind.csv")

    # ---- gate (prereg sec. 7)
    W = pd.read_csv(out / "wm_eval.csv")
    gsel = W[(W.model.str.contains("minbase")) & (W.h == 1) & (W.phase == "grasp")].iloc[0]
    g = GA[(GA.subset == "pooled") & (GA.outcome == "delta")].set_index("method")
    c1 = bool(g.loc["s_wm-s_t040", "ci_lo"] > 0)
    c2 = bool(g.loc["s_wm", "ci_lo"] > 0)
    c3 = bool(gsel.ci_hi < 0)
    orc = g.loc["s_oracle"]
    gate = dict(variant=variant, cond1_wm_minus_t040_lo=float(g.loc["s_wm-s_t040", "ci_lo"]), cond1=c1,
                cond2_wm_lo=float(g.loc["s_wm", "ci_lo"]), cond2=c2,
                cond3_grasp_h1_diff=float(gsel.nmse), cond3_ci_hi=float(gsel.ci_hi), cond3_baseline=gsel.model, cond3=c3,
                GO=bool(c1 and c2 and c3),
                oracle_rho=float(orc.rho), oracle_ci=[float(orc.ci_lo), float(orc.ci_hi)],
                oracle_signal_weak=bool(orc.ci_lo <= 0 or orc.rho < 0.1), t040_original=dict(rho=0.081, ci=[0.013, 0.143]))
    (out / "gate.json").write_text(json.dumps(gate, indent=1))
    print(json.dumps(gate, indent=1))


if __name__ == "__main__":
    main()
