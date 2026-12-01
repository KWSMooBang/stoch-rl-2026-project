"""T056 stage 1: AR(1) (OU) exploration-noise sweep at the GRPO start (mu = 0), no training; single process.

Training regime of E2 (pi0.5 noise xi independent per env, residual noise on). Same 24 train episode ids as T045/T046
(pick_eids seed 45) and the same standard-normal stream xi_t as T046 for every condition (paired by state and draw):
    eps_0 = xi_0,   eps_t = rho eps_{t-1} + sqrt(1 - rho^2) xi_t   (fresh at every episode start),   u_t = sigma eps_t
rho = 0 reproduces T046 S15 / S20 exactly (same generator, same draws, same order). Marginal std stays sigma.
Conditions: R{0,5,8}S{15,20} = rho {0, 0.5, 0.8} x log sigma {-1.5, -2.0} (all 7 dims), plus B0 = residual off
(u = 0; 8 more base rollouts per state for the discovery set, together with T045 init cond C).
Outcome = success_once (the GRPO reward).
usage: vla_residual/t056_py.sh vla_residual.t056_stage1 --out /outputs/StochRL/t056/sweep [--conds R0S15,...]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

from vla_residual import core as V
from vla_residual.t045_stage1 import pick_eids
from vla_residual.validate import make_cfg

CONDS = {f"R{r}S{s}": (r / 10, -s / 10) for r in (0, 5, 8) for s in (15, 20)}
CONDS["B0"] = (0.0, None)
ORDER = ["R0S15", "R0S20", "R5S15", "R5S20", "R8S15", "R8S20", "B0"]


def ar1_noise(xi, rho):
    """xi: (B, T, A) iid N(0,1) -> AR(1) eps with stationary N(0,1) marginals, eps_0 = xi_0."""
    eps = torch.empty_like(xi)
    eps[:, 0] = xi[:, 0]
    c = math.sqrt(1.0 - rho * rho)
    for t in range(1, xi.shape[1]):
        eps[:, t] = rho * eps[:, t - 1] + c * xi[:, t]
    return eps


def run_cond(env, rho, logstd, eids, B, eps_seed):
    """Same loop as t045_stage1.run_cond (cond A, mu = 0) with u = sigma eps_t. xi_t is drawn per decision with the
    T045/T046 generator call (torch.randn((B, 7), generator=gen)), so rho = 0 is T046's u stream bit for bit."""
    G = env.group_size
    env.train_crn = False
    env.log_rollouts = False
    gen = torch.Generator().manual_seed(eps_seed)
    rows = []
    for b0 in range(0, len(eids), B // G):
        batch = eids[b0:b0 + B // G]
        assert len(batch) == B // G
        q = iter(batch)
        env._draw_eids = lambda n: torch.tensor([next(q) for _ in range(n // G)]).repeat_interleave(G)
        obs, _ = env.reset()
        assert env.eids.tolist() == torch.tensor(batch).repeat_interleave(G).tolist()
        done_dec = torch.full((B,), -1)
        eps = None
        for d in range(V.T_DEC):
            mu = torch.zeros(B, V.ACT_DIM)
            if logstd is None:
                u = mu
            else:
                xi = torch.randn(mu.shape, generator=gen)
                eps = xi if eps is None else rho * eps + math.sqrt(1.0 - rho * rho) * xi
                u = mu + torch.exp(torch.full((1, V.ACT_DIM), logstd)) * eps  # float32 exp as in T046
            obs_l, r, te, tr, inf = env.chunk_step(u[:, None].to(env.device))
            dn = (te[:, 0] | tr[:, 0]).cpu()
            done_dec[dn & (done_dec < 0)] = d + 1
        ep = inf[0]["episode"]
        once = ep["success_once"].cpu()
        end = ep["success_at_end"].cpu()
        for i in range(B):
            rows.append(dict(eid=int(env.eids[i]), group=b0 + i // G, slot=i % G, once=bool(once[i]),
                             end=bool(end[i]), done_dec=int(done_dec[i])))
        print(f"[t056] rho {rho} logstd {logstd} batch {b0 // (B // G)} once {once.float().mean():.3f}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default=",".join(ORDER))
    ap.add_argument("--n_states", type=int, default=24)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=45)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = make_cfg("train", group_size=8, auto_reset=False, ignore_term=False)
    cfg.seed = a.seed
    env = V.ResidualVLAEnv(cfg, a.batch, 0, 1, None)
    eids = pick_eids(env, a.n_states, a.seed)
    conds = a.conds.split(",")
    meta = dict(eids=eids, batch=a.batch, seed=a.seed, conds={c: dict(rho=CONDS[c][0], logstd=CONDS[c][1]) for c in conds},
                gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                regime="A (xi independent + residual noise on), mu = 0; B0 = residual off")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    t0 = time.time()
    for c in conds:
        tc = time.time()
        rho, ls = CONDS[c]
        rows = run_cond(env, rho, ls, eids, a.batch, eps_seed=a.seed * 1000 + 1)
        with open(out / "episodes.jsonl", "a") as f:
            for r in rows:
                r["cond"] = c
                f.write(json.dumps(r) + "\n")
        print(f"[t056] cond {c} done {time.time() - tc:.0f}s (total {time.time() - t0:.0f}s)", flush=True)
    (out / "wall_s.txt").write_text(f"{time.time() - t0:.1f}\n")


if __name__ == "__main__":
    main()
