"""T045 GRPO gradient statistics from logged rollouts (CPU).

Definition (written once, used for stage 1 and for the training runs):
  R_i = success_once (GRPO reward), groups of 8 consecutive episodes (same episode id).
  A_i = (R_i - mean_g R) / (std_g R (unbiased) + 1e-6)                      (RLinf compute_grpo_advantages)
  L_i = number of loss-masked decisions (decisions up to and including the first done)
  g_g = (1/8) sum_{i in g} A_i (1/L_i) sum_{t < L_i} grad_theta log pi_theta(u_it | o_it)
        = per-group term of the RLinf GRPO gradient at ratio 1 (token-mean with masked_mean_ratio: every episode has
          total weight 1), i.e. the gradient of the first minibatch step up to sign and a constant.
  gbar = mean_g g_g over the G groups of one update (G = 8 in training: 2 rollout epochs x 4 groups).
  tr_cov  = sum_g ||g_g - gbar||^2 / (G - 1)       (between-group gradient variance, trace)
  noise   = tr_cov / G                              (variance of gbar, trace)
  signal  = ||gbar||^2 - noise                      (unbiased ||E gbar||^2)
  nsr     = noise / ||gbar||^2                      (fraction of ||gbar||^2 that is noise; reported at G = 8:
            nsr8 = (tr_cov / 8) / (signal + tr_cov / 8)) -> comparable between stage 1 (G = 24 / 16) and runs.
  zero_adv_frac = fraction of groups with all-equal outcomes (A = 0).
  Parameters: "all" (MLP backbone + mean head + log std) and "head" (mean head + log std).
usage:
  python -m vla_residual.t045_gradstats stage1 --dir /outputs/StochRL/t045/stage1
  python -m vla_residual.t045_gradstats run --run_dir /outputs/StochRL/runs/t045-crn-s0
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import torch

from vla_residual.t045_stage1 import load_policy

G8 = 8


def group_adv(once, gs=8):
    r = torch.as_tensor(once, dtype=torch.float64).reshape(-1, gs)
    a = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True, unbiased=True) + 1e-6)
    return a.reshape(-1), (r.std(1) == 0)


def group_grads(pol, states, u, once, done_dec, gs=8):
    """Per-group gradient vectors (n_groups, n_params) for "all" and the head subset."""
    A, zero = group_adv(once, gs)
    names = [n for n, _ in pol.named_parameters()]
    params = [p for _, p in pol.named_parameters()]
    head = torch.cat([torch.full((p.numel(),), n.startswith(("actor_mean", "actor_logstd")), dtype=torch.bool)
                      for n, p in zip(names, params)])
    n_ep = states.shape[0]
    L = torch.as_tensor(done_dec).long().clamp(min=1)
    out = []
    for g in range(n_ep // gs):
        sl = slice(g * gs, (g + 1) * gs)
        if bool(zero[g]):
            out.append(torch.zeros(head.numel(), dtype=torch.float64))
            continue
        s = torch.as_tensor(states[sl]).float()
        uu = torch.as_tensor(u[sl]).float()
        T = s.shape[1]
        mask = (torch.arange(T)[None] < L[sl][:, None]).float()
        mu, ls = pol(s.reshape(-1, s.shape[-1]))
        lp = torch.distributions.Normal(mu, ls.exp()).log_prob(uu.reshape(-1, uu.shape[-1])).sum(-1).reshape(gs, T)
        w = (A[sl].float() / L[sl].float())[:, None] * mask / gs
        obj = (w * lp).sum()
        gr = torch.autograd.grad(obj, params)
        out.append(torch.cat([x.reshape(-1) for x in gr]).double())
    return torch.stack(out), head, zero


def stats(gg, zero):
    G = gg.shape[0]
    gbar = gg.mean(0)
    tr_cov = float(((gg - gbar) ** 2).sum() / (G - 1))
    n2 = float((gbar ** 2).sum())
    noise = tr_cov / G
    signal = n2 - noise
    nz = gg[~zero]
    cos = None
    if len(nz) >= 2:
        nn_ = nz / nz.norm(dim=1, keepdim=True).clamp(min=1e-30)
        c = nn_ @ nn_.T
        cos = float((c.sum() - c.diag().sum()) / (len(nz) * (len(nz) - 1)))
    return dict(G=G, zero_adv_frac=float(zero.float().mean()), gbar_norm2=n2, tr_cov=tr_cov, noise=noise,
                signal=signal, nsr=noise / n2 if n2 > 0 else None,
                nsr8=(tr_cov / G8) / (signal + tr_cov / G8) if (signal + tr_cov / G8) > 0 else None,
                mean_group_norm2=float((gg ** 2).sum(1).mean()), pair_cos_nonzero=cos)


def both(gg, head, zero):
    return dict(all=stats(gg, zero), head=stats(gg[:, head], zero))


def boot_nsr8(gg_by_cond, zero_by_cond, n_boot=2000, seed=0):
    """Group bootstrap (paired over states when the conditions share the same episode ids) of nsr8 per condition and
    of the A - B difference."""
    rng = np.random.RandomState(seed)
    conds = list(gg_by_cond)
    G = gg_by_cond[conds[0]].shape[0]
    res = {c: [] for c in conds}
    for _ in range(n_boot):
        idx = torch.as_tensor(rng.randint(0, G, G))
        for c in conds:
            s = stats(gg_by_cond[c][idx], zero_by_cond[c][idx])["nsr8"]
            res[c].append(np.nan if s is None else s)
    out = {c: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for c, v in res.items()}
    if "A" in res and "B" in res:
        d = np.array(res["A"]) - np.array(res["B"])
        out["A_minus_B"] = [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]
    return out


def cmd_stage1(d):
    d = Path(d)
    out = {}
    for pdir in sorted(p for p in d.iterdir() if p.is_dir()):
        pol = load_policy(pdir.name)
        gg_c, z_c, res = {}, {}, {}
        for f in sorted(pdir.glob("rollouts_*.npz")):
            c = f.stem.split("_")[1]
            z = np.load(f)
            gg, head, zero = group_grads(pol, z["states"], z["u"], z["once"], z["done_dec"])
            gg_c[c], z_c[c] = gg, zero
            res[c] = both(gg, head, zero)
        if gg_c:
            res["boot_nsr8_all"] = boot_nsr8(gg_c, z_c)
            res["boot_nsr8_head"] = boot_nsr8({c: g[:, head] for c, g in gg_c.items()}, z_c)
        out[pdir.name] = res
    (d / "gradstats.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({p: {c: (v["all"]["nsr8"], v["head"]["nsr8"]) for c, v in r.items() if c in "ABCD"}
                      for p, r in out.items()}, indent=1))


def ckpt(run_dir, step):
    f = glob.glob(f"{run_dir}/rlinf_logs/*/checkpoints/global_step_{step}/actor/model_state_dict/full_weights.pt")
    return f[0] if f else None


def cmd_run(run_dir, per_update=2):
    run_dir = Path(run_dir)
    files = sorted((run_dir / "rollouts").glob("r*.npz"))
    rows = []
    for k in range(len(files) // per_update):
        zs = [np.load(f) for f in files[k * per_update:(k + 1) * per_update]]
        once = np.concatenate([z["once"] for z in zs])
        # T048: GRPO reward = logged episode score (vhat_score runs) instead of success_once
        has_score = all("score" in z.files for z in zs)
        R = np.concatenate([z["score"] for z in zs]) if has_score else once.astype(float)
        zero = group_adv(R)[1]
        row = dict(update=k + 1, train_once=float(once.mean()), zero_adv_frac=float(zero.float().mean()),
                   zero_adv_frac_sparse=float(group_adv(once)[1].float().mean()), reward="score" if has_score else "once",
                   n_groups=int(len(zero)), crn=bool(zs[0]["crn"]))
        # weights: latest saved checkpoint after <= k updates (exact when saved every update; with save_interval 9
        # the weights are up to 8 updates stale; updates before the first checkpoint get no gradient statistics)
        prev = [s for s in range(k, 0, -1) if ckpt(run_dir, s) is not None]
        c = ckpt(run_dir, prev[0]) if prev else None
        row["grad_weights_step"] = prev[0] if prev else None
        if c is not None:
            pol = load_policy(c)
            gg, head, zr = group_grads(pol, np.concatenate([z["states"] for z in zs]),
                                       np.concatenate([z["u"] for z in zs]), R,
                                       np.concatenate([z["done_dec"] for z in zs]))
            row["grad"] = both(gg, head, zr)
        rows.append(row)
    (run_dir / "t045_gradstats.json").write_text(json.dumps(rows, indent=1))
    return rows


def adv0_from_episodes(path, gs=8, per_update=64):
    """E2-comparable zero-advantage-group fraction and train success per update from train_episodes.jsonl
    (consecutive blocks of 8 episodes with the same eid = one group; RLinf logs 64 episodes per update)."""
    eps = [json.loads(l) for l in open(path)]
    rows = []
    for k in range(len(eps) // per_update):
        blk = eps[k * per_update:(k + 1) * per_update]
        groups = {}
        for e in blk:
            groups.setdefault(e["eid"], []).append(bool(e["success_once"]))
        z = [len(set(v)) == 1 for v in groups.values() if len(v) == gs]
        rows.append(dict(update=k + 1, train_once=float(np.mean([e["success_once"] for e in blk])),
                         zero_adv_frac=float(np.mean(z)) if z else None, n_groups=len(z)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stage1", "run", "episodes"])
    ap.add_argument("--dir")
    ap.add_argument("--run_dir")
    a = ap.parse_args()
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    if a.cmd == "stage1":
        cmd_stage1(a.dir)
    elif a.cmd == "run":
        rows = cmd_run(a.run_dir)
        print(json.dumps([dict(update=r["update"], once=r["train_once"], z=r["zero_adv_frac"],
                               nsr8=r.get("grad", {}).get("all", {}).get("nsr8")) for r in rows]))
    else:
        print(json.dumps(adv0_from_episodes(Path(a.run_dir) / "train_episodes.jsonl")))


if __name__ == "__main__":
    main()
