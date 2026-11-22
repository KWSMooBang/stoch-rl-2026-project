"""T041: JitRL (arXiv 2601.18510) stage 1 -- training-free kNN return-memory advantage, offline same-state ranking.

CPU only. Memory = T017 TRAIN split (buffer pre-success decisions + train branch candidates) from T019 data.npz.
Queries = val/test branch states (16 candidates). Metric = T019 conc_1c (+ state bootstrap CI). See
repcritic/reports/t041_prereg.md for the pre-registered design and decision rule.

  python -m repcritic.t041_jitrl --out /outputs/StochRL/t041
"""
import argparse
import itertools
import json
import os

import numpy as np

from repcritic.e04_critic import conc, conc_parts
from repcritic.e04_report import boot_conc

T19 = "/workspace/stochrl_t019"
T18 = "/workspace/stochrl_t018"
T40 = "/workspace/stochrl_t040/data.npz"
KS = [5, 10, 20, 50, 100, 200, 500]
CS = [4, 8, 16, 32, 64]
HS = [0.1, 0.2, 0.3, 0.5, 1, 2, 4]
LABELS = ["succ", "ret"]
PCA_D = 128
NBOOT = 2000


# ------------------------------------------------------------------ fixed representations
def state_rep(D):
    tr = D["split"] == "train"
    X = np.load(f"{T18}/cache/feat_vlm17_img_mean.npy").astype(np.float32)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    X = np.clip((X - mu) / sd, -5, 5)
    m = X[tr].mean(0)
    _, _, Vt = np.linalg.svd(X[tr] - m, full_matrices=False)
    Z = (X - m) @ Vt[:PCA_D].T
    return (Z / np.linalg.norm(Z, axis=1, keepdims=True)).astype(np.float32)


def kmeans(X, C, seed=0, iters=100):
    rs = np.random.RandomState(seed)
    cent = [X[rs.randint(len(X))]]
    for _ in range(C - 1):  # k-means++
        d2 = ((X[:, None] - np.array(cent)[None]) ** 2).sum(-1).min(1)
        cent.append(X[rs.choice(len(X), p=d2 / d2.sum())])
    cent = np.array(cent)
    for _ in range(iters):
        lab = ((X[:, None] - cent[None]) ** 2).sum(-1).argmin(1)
        new = np.array([X[lab == c].mean(0) if (lab == c).any() else cent[c] for c in range(C)])
        if np.allclose(new, cent):
            break
        cent = new
    return cent


def assign(X, cent):
    return ((X[:, None] - cent[None]) ** 2).sum(-1).argmin(1)


# ------------------------------------------------------------------ memory
class Memory:
    """Flattened memory rows; 'memory state' = decision row (buffer row + its branch rows if any)."""

    def __init__(self, D, Z, ep_keep=None):
        tr = (D["split"] == "train") & D["pre"]
        if ep_keep is not None:
            tr &= np.isin(D["episode"], ep_keep)
        srows = np.where(tr)[0]
        sidx = {r: i for i, r in enumerate(srows)}
        A5 = D["A"][:, :5, :].reshape(len(D["A"]), -1)
        bA5 = D["b_A"][:, :5, :].reshape(len(D["b_A"]), -1)
        a, gs, gr, st, isbr, res = [], [], [], [], [], []
        a.append(A5[srows]); gs.append(D["success_once"][srows].astype(np.float32)); gr.append(D["value"][srows])
        st.append(np.arange(len(srows))); isbr.append(np.zeros(len(srows), bool)); res.append(np.full(len(srows), np.nan))
        bm = np.where((D["b_split"] == "train") & np.isin(D["b_row"], srows))[0]
        a.append(bA5[bm]); gs.append(D["b_y"][bm]); gr.append(D["b_q"][bm])
        st.append(np.array([sidx[r] for r in D["b_row"][bm]])); isbr.append(np.ones(len(bm), bool))
        rr = D["b_y"][bm].copy()
        for s in np.unique(D["b_state"][bm]):
            m = D["b_state"][bm] == s
            rr[m] -= rr[m].mean()
        res.append(rr)
        self.a_raw = np.concatenate(a)
        self.G = {"succ": np.concatenate(gs), "ret": np.concatenate(gr), "resid": np.concatenate(res)}
        self.st = np.concatenate(st)
        self.isbr = np.concatenate(isbr)
        self.srows = srows
        self.zs = Z[srows]
        self.ep = D["episode"][srows]
        self.row_ep = self.ep[self.st]


class ActNorm:
    def __init__(self, D):
        tr = (D["split"] == "train") & D["pre"]
        A5 = np.concatenate([D["A"][tr][:, :5].reshape(tr.sum(), -1),
                             D["b_A"][D["b_split"] == "train"][:, :5].reshape(-1, 35)])
        self.mu, self.sd = A5.mean(0), A5.std(0) + 1e-6
        X = (A5 - self.mu) / self.sd
        rs = np.random.RandomState(0)
        i, j = rs.randint(0, len(X), 20000), rs.randint(0, len(X), 20000)
        self.med = float(np.median(np.linalg.norm(X[i] - X[j], axis=1)))

    def __call__(self, A):
        return ((A - self.mu) / self.sd).astype(np.float32)


# ------------------------------------------------------------------ queries & scoring
class Queries:
    """groups of candidates sharing one state. zq [S,d], A [S,C,35] (normalized), y list, ep list."""

    def __init__(self, zq, A, ys, ids, eps=None):
        self.zq, self.A, self.ys, self.ids, self.eps = zq, A, ys, ids, eps


def prep(mem, Q, an, excl_ep=False):
    """Precompute neighbor state order and squared action distances to all memory rows."""
    ma = an(mem.a_raw)
    sim = Q.zq @ mem.zs.T                                    # [S, n_states]
    if excl_ep:
        for i, e in enumerate(Q.eps):
            sim[i, mem.ep == e] = -np.inf
    order = np.argsort(-sim, 1)[:, :max(KS)]
    m2 = (ma ** 2).sum(-1)
    d2 = []  # list of [C_i, n_rows] (candidate count may differ per state)
    for A in Q.A:
        qa = an(A)
        d2.append(np.maximum((qa ** 2).sum(-1)[:, None] + m2[None] - 2 * qa @ ma.T, 0))
    excl = None
    if excl_ep:
        excl = np.stack([mem.row_ep == e for e in Q.eps])     # [S, n_rows]
    return dict(order=order, d2=d2, ma=ma, excl=excl)


def rows_of_states(mem, states):
    return np.where(np.isin(mem.st, states))[0]


def score_J1(mem, P, k, lab_m, lab_q, label):
    """JitRL original: Q = mean G of same-cluster rows among k neighbor states; missing cluster -> V."""
    G = mem.G[label]
    out = []
    for i in range(len(P["order"])):
        r = rows_of_states(mem, P["order"][i, :k])
        V = G[r].mean()
        q = np.full(len(lab_q[i]), V)
        for c, l in enumerate(lab_q[i]):
            m = lab_m[r] == l
            if m.any():
                q[c] = G[r][m].mean()
        out.append(q - V)
    return out


def nw(d2, G, h2):
    """Nadaraya-Watson with shift for numerical stability (ratio invariant). d2 [C, n]."""
    w = np.exp(-(d2 - d2.min(1, keepdims=True)) / (2 * h2))
    return (w * G[None]).sum(1) / w.sum(1)


def score_J2(mem, P, k, h, label, med):
    G = mem.G[label]
    out = []
    for i in range(len(P["order"])):
        r = rows_of_states(mem, P["order"][i, :k])
        if label == "resid":
            r = r[mem.isbr[r]]
            if len(r) == 0:
                out.append(np.zeros(P["d2"][i].shape[0])); continue
        out.append(nw(P["d2"][i][:, r], G[r], (h * med) ** 2))
    return out


def score_A(mem, P, h, label, med):
    """control (a): action kernel over the whole memory (state ignored)."""
    G = mem.G[label]
    out = []
    for i in range(len(P["d2"])):
        keep = slice(None) if P["excl"] is None else ~P["excl"][i]
        out.append(nw(P["d2"][i][:, keep], G[keep], (h * med) ** 2))
    return out


def score_A1(mem, P, lab_m, lab_q, label):
    """control (a'): J1 cluster mean over the whole memory."""
    G = mem.G[label]
    out = []
    for i in range(len(lab_q)):
        keep = np.ones(len(G), bool) if P["excl"] is None else ~P["excl"][i]
        V = G[keep].mean()
        out.append(np.array([G[keep & (lab_m == l)].mean() if (keep & (lab_m == l)).any() else V for l in lab_q[i]]))
    return out


def parts_of(scores, Q):
    s = np.concatenate(scores)
    y = np.concatenate(Q.ys)
    g = np.concatenate([[sid] * len(sc) for sid, sc in zip(Q.ids, scores)])
    return conc_parts(s, y, g)


def cval(scores, Q):
    return conc(parts_of(scores, Q))


def boot_diff(pa, pb, n=NBOOT, seed=0):
    st = sorted(pa)
    Na, Da = np.array([pa[s][0] for s in st]), np.array([pa[s][1] for s in st])
    Nb, Db = np.array([pb[s][0] for s in st]), np.array([pb[s][1] for s in st])
    pt = Na.sum() / Da.sum() - Nb.sum() / Db.sum()
    rs = np.random.RandomState(seed)
    bs = []
    for _ in range(n):
        ii = rs.randint(0, len(st), len(st))
        bs.append(Na[ii].sum() / max(Da[ii].sum(), 1) - Nb[ii].sum() / max(Db[ii].sum(), 1))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(pt), float(lo), float(hi)


def pick_gain(scores, Q):
    g = []
    for sc, y in zip(scores, Q.ys):
        top = np.isclose(sc, sc.max())
        g.append(y[top].mean() - y.mean())
    return float(np.mean(g))


# ------------------------------------------------------------------ query sets
def branch_queries(D, Z, sp):
    m = np.where(D["b_split"] == sp)[0]
    ids = list(dict.fromkeys(D["b_state"][m]))
    zq, A, ys, eps = [], [], [], []
    for s in ids:
        r = m[D["b_state"][m] == s]
        zq.append(Z[D["b_row"][r[0]]]); A.append(D["b_A"][r][:, :5].reshape(len(r), -1)); ys.append(D["b_y"][r])
        eps.append(D["episode"][D["b_row"][r[0]]])
    return Queries(np.stack(zq), A, ys, ids, eps)


def oracle_queries(D, Z, sp):
    m = np.where((D["b_split"] == sp) & (D["b_ncont"] >= 4))[0]
    ids = list(dict.fromkeys(D["b_state"][m]))
    zq, A, ys = [], [], []
    for s in ids:
        r = m[D["b_state"][m] == s]
        zq.append(Z[D["b_row"][r[0]]]); A.append(D["b_A"][r][:, :5].reshape(len(r), -1)); ys.append(D["b_y"][r])
    return Queries(np.stack(zq), A, ys, ids)


def t040_queries(D, Z):
    T = np.load(T40)
    row_of = {(int(e[2:]), int(d)): i for i, (e, d) in enumerate(zip(D["episode"], D["decision"]))}
    ids = list(dict.fromkeys(T["br_sid"]))
    zq, A, ys, eps, src = [], [], [], [], []
    for s in ids:
        r = np.where((T["br_sid"] == s) & (T["br_name"] != "u0_ind"))[0]
        i = row_of[(int(T["br_eid"][r[0]]), int(T["br_dec"][r[0]]))]
        assert D["split"][i] == "train"
        zq.append(Z[i]); A.append(T["br_A"][r]); ys.append(T["br_succ"][r].mean(1)); eps.append(D["episode"][i])
        src.append(str(T["br_src"][r[0]]))
    Q = Queries(np.stack(zq), A, ys, ids, eps)
    Q.src = np.array(src)
    return Q


# ------------------------------------------------------------------ T019 references (recomputed on CPU)
def t019_critic_scores(D, Qsp):
    import torch
    from repcritic.e04_critic import Critic, load_z
    Zb, _, kind = load_z("Geo", D)
    out = []
    for seed in range(3):
        ck = torch.load(f"/outputs/StochRL/t019/critic_ckpt/Geo_q_buf+br_f1.0/seed{seed}.pt", map_location="cpu",
                        weights_only=False)
        m = Critic(ck["dz"], ck["kind"], "q")
        m.load_state_dict(ck["state_dict"]); m.eval()
        m_ = D["b_split"] == Qsp
        with torch.no_grad():
            s = m.score(torch.from_numpy(Zb[D["b_row"][m_]]), torch.from_numpy(D["b_A"][m_])).numpy()
        out.append(s)
    return out


def action_only_scores(D, sp):
    """same procedure as repcritic.e04_actiononly ridge_action_within (alpha on VAL)."""
    bA, y, st, spl = D["b_A"].reshape(len(D["b_A"]), -1), D["b_y"], D["b_state"], D["b_split"]

    def demean(X, g):
        X = X.copy()
        for s in np.unique(g):
            X[g == s] -= X[g == s].mean(0)
        return X
    tr, va = spl == "train", spl == "val"
    Xtr, ytr = demean(bA[tr], st[tr]), demean(y[tr][:, None], st[tr])[:, 0]
    best = None
    for lam in 10.0 ** np.arange(-2, 5):
        w = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1]), Xtr.T @ ytr)
        v = conc(conc_parts(bA[va] @ w, y[va], st[va]))
        if best is None or v > best[0]:
            best = (v, lam, w)
    return best[2], bA[spl == sp] @ best[2]


def split_by_state(s, D, sp, Q):
    m = D["b_split"] == sp
    st = D["b_state"][m]
    return [s[st == i] for i in Q.ids]


# ------------------------------------------------------------------ selection
def select(mem, an, Qv, Pv, lab_cache):
    """returns dict method -> (best cfg, val conc, sensitivity rows)."""
    sens = []
    res = {}

    def keep(meth, cfg, v):
        sens.append(dict(method=meth, **cfg, val_conc=v))
        if meth not in res or v > res[meth][1] + 1e-12:
            res[meth] = (cfg, v)
    for label in LABELS:
        for C in CS:
            lab_m, lab_qv = lab_cache(C, Qv)
            for k in KS:
                keep("J1", dict(label=label, C=C, k=k), cval(score_J1(mem, Pv, k, lab_m, lab_qv, label), Qv))
            keep("A1", dict(label=label, C=C), cval(score_A1(mem, Pv, lab_m, lab_qv, label), Qv))
        for h in HS:
            for k in KS:
                keep("J2", dict(label=label, k=k, h=h), cval(score_J2(mem, Pv, k, h, label, an.med), Qv))
            keep("A", dict(label=label, h=h), cval(score_A(mem, Pv, h, label, an.med), Qv))
    for h in HS:
        for k in KS:
            keep("J3", dict(label="resid", k=k, h=h), cval(score_J2(mem, Pv, k, h, "resid", an.med), Qv))
    return res, sens


def run_method(meth, cfg, mem, an, Q, P, lab_cache):
    if meth == "J1":
        lab_m, lab_q = lab_cache(cfg["C"], Q)
        return score_J1(mem, P, cfg["k"], lab_m, lab_q, cfg["label"])
    if meth == "A1":
        lab_m, lab_q = lab_cache(cfg["C"], Q)
        return score_A1(mem, P, lab_m, lab_q, cfg["label"])
    if meth in ("J2", "J3"):
        return score_J2(mem, P, cfg["k"], cfg["h"], cfg["label"], an.med)
    if meth == "A":
        return score_A(mem, P, cfg["h"], cfg["label"], an.med)
    raise KeyError(meth)


def make_lab_cache(mem, an):
    cache = {}
    ma = an(mem.a_raw)

    def f(C, Q):
        if C not in cache:
            cache[C] = kmeans(ma, C, seed=0)
        cent = cache[C]
        return assign(ma, cent), [assign(an(A), cent) for A in Q.A]
    return f


def random_scores(Q, seed):
    rs = np.random.RandomState(1000 + seed)
    return [rs.rand(len(y)) for y in Q.ys]


def boot_random(Q, nseed=20):
    pl = [parts_of(random_scores(Q, s), Q) for s in range(nseed)]
    return boot_conc(pl, NBOOT)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/outputs/StochRL/t041")
    ap.add_argument("--skip_curve", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D = dict(np.load(f"{T19}/data.npz"))
    Z = state_rep(D)
    an = ActNorm(D)
    print("action median pair dist", an.med)
    mem = Memory(D, Z)
    print("memory rows", len(mem.st), "states", len(mem.srows), "branch rows", int(mem.isbr.sum()))
    Qv, Qt, Qo = branch_queries(D, Z, "val"), branch_queries(D, Z, "test"), oracle_queries(D, Z, "test")
    print("queries val/test/oracle", len(Qv.ids), len(Qt.ids), len(Qo.ids))
    Pv, Pt, Po = prep(mem, Qv, an), prep(mem, Qt, an), prep(mem, Qo, an)
    lab_cache = make_lab_cache(mem, an)
    best, sens = select(mem, an, Qv, Pv, lab_cache)
    import pandas as pd
    pd.DataFrame(sens).to_csv(f"{a.out}/sensitivity_val.csv", index=False)
    print(json.dumps({k: v for k, v in best.items()}, default=str, indent=1))

    rows, test_parts = [], {}
    for meth in ("J1", "J2", "A", "A1", "J3"):
        cfg, v = best[meth]
        sc = run_method(meth, cfg, mem, an, Qt, Pt, lab_cache)
        p = parts_of(sc, Qt)
        test_parts[meth] = p
        pt, lo, hi = boot_conc([p], NBOOT)
        so = run_method(meth, cfg, mem, an, Qo, Po, lab_cache)
        rows.append(dict(method=meth, cfg=json.dumps(cfg), val_conc=v, test_conc=pt, ci_lo=lo, ci_hi=hi,
                         test_oracle_conc=boot_conc([parts_of(so, Qo)], NBOOT)[0], pick_gain=pick_gain(sc, Qt)))
    # references
    rp = boot_random(Qt)
    rows.append(dict(method="B_random", cfg="20 seeds", val_conc=boot_random(Qv)[0], test_conc=rp[0], ci_lo=rp[1],
                     ci_hi=rp[2], test_oracle_conc=boot_random(Qo)[0], pick_gain=float(np.mean(
                         [pick_gain(random_scores(Qt, s), Qt) for s in range(20)]))))
    w, ao_t = action_only_scores(D, "test")
    _, ao_v = action_only_scores(D, "val")
    ao_sc = split_by_state(ao_t, D, "test", Qt)
    test_parts["action_only"] = parts_of(ao_sc, Qt)
    pt, lo, hi = boot_conc([test_parts["action_only"]], NBOOT)
    rows.append(dict(method="T019_action_only_ridge(recomputed)", cfg="", val_conc=cval(split_by_state(ao_v, D, "val", Qv), Qv),
                     test_conc=pt, ci_lo=lo, ci_hi=hi, test_oracle_conc=np.nan, pick_gain=pick_gain(ao_sc, Qt)))
    try:
        cs = t019_critic_scores(D, "test")
        cr = [split_by_state(s, D, "test", Qt) for s in cs]
        pl = [parts_of(c, Qt) for c in cr]
        pt, lo, hi = boot_conc(pl, NBOOT)
        # seed-mean score for paired difference (z-scored per seed)
        zs = np.mean([(s - s.mean()) / s.std() for s in cs], 0)
        test_parts["t019_critic_ens"] = parts_of(split_by_state(zs, D, "test", Qt), Qt)
        rows.append(dict(method="T019_critic_Geo_q_buf+br(recomputed, 3-seed mean)", cfg="", val_conc=0.591, test_conc=pt,
                         ci_lo=lo, ci_hi=hi, test_oracle_conc=np.nan,
                         pick_gain=float(np.mean([pick_gain(c, Qt) for c in cr]))))
    except Exception as e:  # noqa
        print("T019 critic recompute failed:", repr(e))
    rows.append(dict(method="T019_critic_reported", cfg="", val_conc=0.591, test_conc=0.544, ci_lo=0.501, ci_hi=0.586,
                     test_oracle_conc=0.565, pick_gain=0.019))
    rows.append(dict(method="noise_ceiling_reported", cfg="", val_conc=0.82, test_conc=0.81, ci_lo=0.79, ci_hi=0.84,
                     test_oracle_conc=np.nan, pick_gain=0.20))
    diffs = []
    for x, y in itertools.product(("J1", "J2", "J3"), ("A", "A1", "action_only", "t019_critic_ens")):
        if y in test_parts:
            d = boot_diff(test_parts[x], test_parts[y])
            diffs.append(dict(method=f"{x} - {y}", diff=d[0], ci_lo=d[1], ci_hi=d[2]))
    pd.DataFrame(rows).to_csv(f"{a.out}/ranking_eval.csv", index=False)
    pd.DataFrame(diffs).to_csv(f"{a.out}/paired_diff.csv", index=False)
    print(pd.DataFrame(rows).to_string()); print(pd.DataFrame(diffs).to_string())

    # ---------------- T040 branch (leave-episode-out memory)
    Q4 = t040_queries(D, Z)
    P4 = prep(mem, Q4, an, excl_ep=True)
    t40 = []
    for meth in ("J1", "J2", "A", "A1", "J3"):
        cfg, _ = best[meth]
        if meth in ("J1", "J2", "J3"):
            sc = run_method_excl(meth, cfg, mem, an, Q4, P4, lab_cache)
        else:
            sc = run_method(meth, cfg, mem, an, Q4, P4, lab_cache)
        p = parts_of_ne(sc, Q4)
        t40.append(dict(method=meth, **boot_tuple(boot_conc([p], NBOOT))))
        for src in ("t026", "t031"):
            ii = np.where(Q4.src == src)[0]
            t40.append(dict(method=f"{meth}[{src}]", **boot_tuple(boot_conc([{Q4.ids[i]: p[Q4.ids[i]] for i in ii}], NBOOT))))
        test_parts[f"t40_{meth}"] = p
    for x in ("J1", "J2", "J3"):
        for y in ("A", "A1"):
            d = boot_diff(test_parts[f"t40_{x}"], test_parts[f"t40_{y}"])
            t40.append(dict(method=f"{x} - {y}", estimate=d[0], ci_lo=d[1], ci_hi=d[2]))
    t40 += [dict(method="T040_full_critic_reported(out-of-fold)", estimate=0.634, ci_lo=0.574, ci_hi=0.693),
            dict(method="T040_action_only_reported", estimate=0.548, ci_lo=0.484, ci_hi=0.609),
            dict(method="T040_split_half_ceiling_reported", estimate=0.719, ci_lo=0.661, ci_hi=0.775)]
    pd.DataFrame(t40).to_csv(f"{a.out}/t040_branch_eval.csv", index=False)
    print(pd.DataFrame(t40).to_string())
    json.dump(dict(best={k: dict(cfg=v[0], val=v[1]) for k, v in best.items()}, action_med=an.med,
                   n_mem_rows=int(len(mem.st)), n_mem_states=int(len(mem.srows))),
              open(f"{a.out}/selection.json", "w"), indent=1, default=float)

    if not a.skip_curve:
        memory_curve(D, Z, an, Qv, Qt, a.out)


def boot_tuple(t):
    return dict(estimate=t[0], ci_lo=t[1], ci_hi=t[2])


def parts_of_ne(scores, Q):
    """T040 definition: pairs with different empirical p (both orders counted once) -> same as conc_parts."""
    return parts_of(scores, Q)


def run_method_excl(meth, cfg, mem, an, Q, P, lab_cache):
    # neighbor order already excludes the query episode's states (prep(excl_ep=True)), so rows are clean.
    return run_method(meth, cfg, mem, an, Q, P, lab_cache)


def memory_curve(D, Z, an, Qv, Qt, out):
    import pandas as pd
    eps = np.unique(D["episode"][D["split"] == "train"])
    rows = []
    for frac in (0.1, 0.3, 1.0):
        for seed in (range(5) if frac < 1 else [0]):
            keep = eps if frac == 1 else np.random.RandomState(seed).choice(eps, int(round(frac * len(eps))), replace=False)
            mem = Memory(D, Z, keep)
            Pv, Pt = prep(mem, Qv, an), prep(mem, Qt, an)
            lc = make_lab_cache(mem, an)
            best, _ = select(mem, an, Qv, Pv, lc)
            for meth in ("J1", "J2", "A", "J3"):
                cfg, v = best[meth]
                sc = run_method(meth, cfg, mem, an, Qt, Pt, lc)
                rows.append(dict(frac=frac, seed=seed, method=meth, cfg=json.dumps(cfg), val_conc=v,
                                 test_conc=cval(sc, Qt), n_mem_rows=len(mem.st)))
            print(rows[-4:])
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/memory_curve_raw.csv", index=False)
    g = df.groupby(["frac", "method"]).agg(test_mean=("test_conc", "mean"), test_sd=("test_conc", "std"),
                                           val_mean=("val_conc", "mean"), n_rows=("n_mem_rows", "mean")).reset_index()
    g.to_csv(f"{out}/memory_curve.csv", index=False)
    print(g.to_string())


if __name__ == "__main__":
    main()
