"""Train WM (1S / AR4) and V_phi ensembles per cross-fit fold on T017 train split (CPU, multiprocess).

  python -m wmgate.train --procs 40
Outputs /workspace/stochrl_t043/models/{wm_1S,wm_AR4,v}_f{fold}_s{seed}.pt, stats.npz, reward_params.json
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn.functional as Fn

from wmgate.data import NC
from wmgate.models import GAMMA, ROOT, VNet, WM, reward_params, stats_from

EPOCHS_WM, EPOCHS_V, BS = 150, 100, 256


def load():
    S = dict(np.load(ROOT / "states.npz"))
    br = dict(np.load(ROOT / "branch.npz"))
    m = br["src"] != "t017"
    fold_of = {int(e): int(f) for e, f in zip(br["eid"][m], br["fold"][m])}
    S["fold"] = np.array([fold_of.get(int(e), -1) for e in S["eid"]])
    return S


def train_mask(S, fold):
    return (S["split"] == "train") & (S["fold"] != fold)


def train_wm(S, fold, seed, variant):
    torch.manual_seed(seed); np.random.seed(seed)
    tm = train_mask(S, fold)
    c, b, a = S["cont"][tm], S["bin"][tm], S["act"][tm]  # [E,17,34], [E,17,5], [E,16,35]
    st = np.load(ROOT / "stats.npz")
    m = WM(st)
    W = 1 if variant == "1S" else 4
    starts = [(e, d) for e in range(len(c)) for d in range(0, 17 - W)]
    starts = np.array(starts)
    T = lambda x: torch.as_tensor(x, dtype=torch.float32)  # noqa: E731
    C, Bn, A = T(c), T(b), T(a)
    dsd = T(st["dsd"])
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    nstep = EPOCHS_WM * int(np.ceil(len(starts) / BS))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, nstep)
    rng = np.random.default_rng(seed)
    for ep in range(EPOCHS_WM):
        perm = rng.permutation(len(starts))
        for i in range(0, len(perm), BS):
            e, d = starts[perm[i:i + BS]].T
            e, d = torch.as_tensor(e), torch.as_tensor(d)
            cc, bb = C[e, d], Bn[e, d]
            loss = 0.0
            for k in range(W):
                cn, lg = m(cc, bb, A[e, d + k])
                loss = loss + (((cn - C[e, d + k + 1]) / dsd) ** 2).mean() + Fn.binary_cross_entropy_with_logits(lg, Bn[e, d + k + 1])
                cc, bb = cn, torch.sigmoid(lg)
            loss = loss / W
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return m, float(loss)


def train_v(S, fold, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    tm = train_mask(S, fold)
    X, B, Y = [], [], []
    for c, b, sc in zip(S["cont"][tm], S["bin"][tm], S["succ_in_chunk"][tm]):
        first = np.where(sc)[0]
        f = first[0] if len(first) else None
        for d in range(16):
            if f is not None and d > f:
                break
            X.append(c[d]); B.append(b[d]); Y.append(GAMMA ** (f - d) if f is not None else 0.0)
    T = lambda x: torch.as_tensor(np.array(x), dtype=torch.float32)  # noqa: E731
    X, B, Y = T(X), T(B), T(Y)
    m = VNet(np.load(ROOT / "stats.npz"))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    nstep = EPOCHS_V * int(np.ceil(len(X) / BS))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, nstep)
    g = torch.Generator().manual_seed(seed)
    for ep in range(EPOCHS_V):
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(perm), BS):
            j = perm[i:i + BS]
            loss = Fn.binary_cross_entropy_with_logits(m(X[j], B[j]), Y[j])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return m, float(loss)


def job(args):
    kind, fold, seed = args
    torch.set_num_threads(2)
    fn = ROOT / "models" / f"{kind}_f{fold}_s{seed}.pt"
    if fn.exists():
        return kind, fold, seed, "exists", 0
    t0 = time.time()
    S = load()
    if kind == "v":
        m, l = train_v(S, fold, seed)
    else:
        m, l = train_wm(S, fold, seed, kind.split("_")[1])
    torch.save(m.state_dict(), fn)
    return kind, fold, seed, l, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=40)
    ap.add_argument("--kinds", default="wm_1S,wm_AR4,v")
    a = ap.parse_args()
    (ROOT / "models").mkdir(exist_ok=True)
    S = load()
    tr = S["split"] == "train"
    c, b, ac = S["cont"][tr], S["bin"][tr], S["act"][tr]
    st = stats_from(c[:, :16].reshape(-1, NC), b[:, :16].reshape(-1, 5), ac.reshape(-1, 35), c[:, 1:].reshape(-1, NC))
    np.savez(ROOT / "stats.npz", **st)
    P = reward_params(c[:, :16].reshape(-1, NC), b[:, :16].reshape(-1, 5), S["phase"][tr][:, :16].reshape(-1))
    (ROOT / "reward_params.json").write_text(json.dumps(P, indent=1))
    print("reward params (train only):", P, flush=True)
    jobs = [(k, f, s) for k in a.kinds.split(",") for f in range(5) for s in range(5)]
    with Pool(a.procs) as pool:
        for r in pool.imap_unordered(job, jobs):
            print(r, flush=True)


if __name__ == "__main__":
    main()
