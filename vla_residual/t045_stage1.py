"""T045 stage 1: within-group outcome variance decomposition (no training; single process, physical GPU 0).

Conditions (train split, group 8 = same episode id / initial state, training-style stochastic residual):
  A  xi independent (self.gen)       + residual noise on   (= E2 training rollouts)
  B  xi shared within group (CRN)    + residual noise on   (= T045 training rollouts)
  C  xi independent                  + residual noise off  (u = mu: base luck only)
  D  xi shared                       + residual noise off  (physics / numeric noise only)
Policies: init (mu = 0, log std -1.5, the GRPO start) and e2 (t022-grpo-s0 global_step_27, its own log std).
Outcome = success_once (the GRPO reward). Same 24 train episode ids for every condition (paired).
Rollout data (states, u, outcome) of A / B are saved for the offline gradient statistics (t045_gradstats.py).
usage: vla_residual/t044_py.sh vla_residual.t045_stage1 --policy init --conds A,B,C,D --out /outputs/StochRL/t045/stage1
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from vla_residual import core as V
from vla_residual.validate import make_cfg

E2_CKPT = ("/outputs/StochRL/runs/t022-grpo-s0/rlinf_logs/t022-grpo-s0/checkpoints/global_step_27/actor/"
           "model_state_dict/full_weights.pt")


class MLP(nn.Module):
    """RLinf MLPPolicy actor (independent std, no tanh on the sampled u; the env applies tanh)."""

    def __init__(self, obs_dim=V.OBS_DIM, act_dim=V.ACT_DIM):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(obs_dim, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(),
                                      nn.Linear(256, 256), nn.Tanh())
        self.actor_mean = nn.Linear(256, act_dim)
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

    def forward(self, s):
        return self.actor_mean(self.backbone(s)), self.actor_logstd.expand(s.shape[0], -1)


def load_policy(name, seed=0):
    torch.manual_seed(seed)
    m = MLP()
    if name == "init":  # vr_init zero_last + init_logstd -1.5 (backbone weights are irrelevant: mean is 0)
        with torch.no_grad():
            m.actor_mean.weight.zero_(); m.actor_mean.bias.zero_(); m.actor_logstd.fill_(-1.5)
    elif name == "e2":
        m.load_state_dict(torch.load(E2_CKPT, map_location="cpu"))
    else:
        m.load_state_dict(torch.load(name, map_location="cpu"))
    return m.eval()


def pick_eids(env, n, seed):
    g = torch.Generator().manual_seed(seed)
    held = set(env.heldout.tolist())
    out = []
    while len(out) < n:
        e = int(torch.randint(0, env.total, (1,), generator=g))
        if e not in env.excluded and e not in held and e not in out:
            out.append(e)
    return out


def run_cond(env, pol, cond, eids, B, eps_seed, save_dir):
    crn = cond in ("B", "D")
    noise_on = cond in ("A", "B")
    G = env.group_size
    env.train_crn = crn
    env.log_rollouts = False
    gen = torch.Generator().manual_seed(eps_seed)  # residual exploration noise (same stream for A and B)
    rows, data = [], []
    for b0 in range(0, len(eids), B // G):
        batch = eids[b0:b0 + B // G]
        assert len(batch) == B // G
        q = iter(batch)
        env._draw_eids = lambda n: torch.tensor([next(q) for _ in range(n // G)]).repeat_interleave(G)
        obs, _ = env.reset()
        assert env.eids.tolist() == torch.tensor(batch).repeat_interleave(G).tolist()
        S, U = [], []
        done_dec = torch.full((B,), -1)
        for d in range(V.T_DEC):
            st = obs["states"].float().cpu()
            with torch.no_grad():
                mu, ls = pol(st)
                u = mu + (torch.exp(ls) * torch.randn(mu.shape, generator=gen) if noise_on else 0.0)
            S.append(st.half()); U.append(u)
            obs_l, r, te, tr, inf = env.chunk_step(u[:, None].to(env.device))
            obs = obs_l[0]
            dn = (te[:, 0] | tr[:, 0]).cpu()
            done_dec[dn & (done_dec < 0)] = d + 1
        ep = inf[0]["episode"]
        once = ep["success_once"].cpu()
        end = ep["success_at_end"].cpu()
        for i in range(B):
            rows.append(dict(cond=cond, eid=int(env.eids[i]), group=b0 + i // G, slot=i % G, once=bool(once[i]),
                             end=bool(end[i]), done_dec=int(done_dec[i])))
        if noise_on:
            data.append(dict(states=torch.stack(S, 1).numpy(), u=torch.stack(U, 1).numpy(),
                             once=once.numpy(), done_dec=done_dec.numpy(), eids=env.eids.numpy().copy()))
        print(f"[stage1] cond {cond} batch {b0 // (B // G)} once {once.float().mean():.3f}", flush=True)
    if data and save_dir is not None:
        np.savez_compressed(save_dir / f"rollouts_{cond}.npz",
                            **{k: np.concatenate([x[k] for x in data]) for k in data[0]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="init")
    ap.add_argument("--conds", default="A,B,C,D")
    ap.add_argument("--n_states", type=int, default=24)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=45)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out) / a.policy
    out.mkdir(parents=True, exist_ok=True)
    cfg = make_cfg("train", group_size=8, auto_reset=False, ignore_term=False)
    cfg.seed = a.seed
    env = V.ResidualVLAEnv(cfg, a.batch, 0, 1, None)
    pol = load_policy(a.policy)
    eids = pick_eids(env, a.n_states, a.seed)
    meta = dict(policy=a.policy, eids=eids, batch=a.batch, seed=a.seed, logstd=pol.actor_logstd.detach().tolist(),
                gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    t0 = time.time()
    for c in a.conds.split(","):
        tc = time.time()
        rows = run_cond(env, pol, c, eids, a.batch, eps_seed=a.seed * 1000 + 1, save_dir=out)
        with open(out / "episodes.jsonl", "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"[stage1] {a.policy} cond {c} done {time.time() - tc:.0f}s (total {time.time() - t0:.0f}s)", flush=True)
    (out / "wall_s.txt").write_text(f"{time.time() - t0:.1f}\n")


if __name__ == "__main__":
    main()
