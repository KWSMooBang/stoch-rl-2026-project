"""T060 A2: within-group outcome variance decomposition on RoboTwin adjust_bottle + DR (T045 method, no training).

Single process, physical GPU 0, the RLinf env class itself (rt_core.ResidualRoboTwinEnv, train split: success
terminates, done slots are not simulated) with 4 envs; a GRPO group of 8 = 2 consecutive resets of the 4 envs on
the same train seed (as T059 training: seed_group 8 over 2 rollout epochs).

Two noise sources per decision (4 decisions per episode):
  xi  = pi0.5 flow-matching initial noise [50, 32]. pi0.5 sample_actions (RLinf openpi pi0.py) integrates the
        flow ODE with Euler steps (5) from x_1 = noise; preprocess_observation(train=False) has no augmentation, so
        given the observation the chunk is a deterministic function of xi. Control = the `noise` tensor handed to
        FrozenPi05.act, i.e. ResidualRoboTwinEnv._noise is replaced:
          shared       xi(state, decision)        -> same tensor for all 8 members at the same decision index
          independent  xi(state, decision, slot)  -> one tensor per member
  eps = residual exploration noise u = mu + sigma * eps (RLinf MLPPolicy, independent std). on / off (u = mu).
        eps(state, slot, decision) is the same stream in A and B (paired).
Conditions: A xi indep + eps on (= T059 training rollouts), B xi shared + eps on, C xi indep + eps off,
            D xi shared + eps off (physics / renderer only; all 8 members get identical inputs).
D2 = D re-run on the first --repeat_d states (determinism check: same seed repeat must agree).
All generators are seeded from (tag, state seed, decision, slot, rep) -> a rerun is bit-reproducible up to
simulator / renderer nondeterminism.
Outcome = success_once (the GRPO reward). Policies: init (mu = 0, log std -1.5 = frozen base + exploration noise)
or a RLinf full_weights.pt (its own log std).
usage: vla_residual/t060_offharness.sh A2-x vla_residual/t058_py.sh <wt>/vla_residual/t060_decomp.py \
         --policy init --conds A,B --out /outputs/StochRL/t060/decomp
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vla_residual import rt_core as R  # noqa: E402

ENV_YAML = Path(__file__).resolve().parent / "configs/env/vla_residual_robotwin.yaml"
G = 8  # GRPO group size


def h64(*key):
    return int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:8], "little") & ((1 << 63) - 1)


class MLP(nn.Module):
    """RLinf MLPPolicy actor (independent std; the env applies tanh to the sampled u)."""

    def __init__(self, obs_dim=R.OBS_DIM, act_dim=R.ADIM):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(obs_dim, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(),
                                      nn.Linear(256, 256), nn.Tanh())
        self.actor_mean = nn.Linear(256, act_dim)
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

    def forward(self, s):
        return self.actor_mean(self.backbone(s)), self.actor_logstd.expand(s.shape[0], -1)


def load_policy(name, init_logstd=-1.5):
    torch.manual_seed(0)
    m = MLP()
    if name == "init":  # vr_init zero_last + init_logstd (backbone irrelevant: mean is exactly 0)
        with torch.no_grad():
            m.actor_mean.weight.zero_(); m.actor_mean.bias.zero_(); m.actor_logstd.fill_(init_logstd)
    else:
        sd = torch.load(name, map_location="cpu")
        m.load_state_dict({k: v for k, v in sd.items() if not k.startswith("value_head")})
    m.requires_grad_(False)
    return m.eval()


def make_env(B, env_yaml=ENV_YAML):
    from omegaconf import OmegaConf

    y = OmegaConf.load(env_yaml).vla_residual
    cfg = OmegaConf.create({"seed": 0, "auto_reset": False, "ignore_terminations": False, "group_size": 1,
                            "video_cfg": {}, "vla_residual": {
                                "split": "train", "exec_len": int(y.exec_len), "max_decisions": int(y.max_decisions),
                                "dr": str(y.dr), "alpha": list(y.alpha), "squash": "tanh", "seed_group": 0}})
    return R.ResidualRoboTwinEnv(cfg, B, 0, 1, None)


def run_group(env, pol, state, cond, rep):
    """8 episodes on one train seed = 2 resets of the B=4 envs. Returns per-member rows."""
    shared = cond.startswith(("B", "D"))
    eps_on = cond.startswith(("A", "B"))
    B = env.B
    rows = []
    for h in range(G // B):
        env._draw_seeds = lambda n: torch.full((n,), int(state), dtype=torch.long)

        def _noise(idx, h=h):
            zs = []
            for i in idx:
                slot = h * B + int(i)
                key = ("xi", int(state), int(env.dec[i]), -1 if shared else slot, rep)
                zs.append(torch.randn(*env.vla.noise_shape, generator=torch.Generator().manual_seed(h64(*key))))
            return torch.stack(zs)

        env._noise = _noise
        obs, _ = env.reset()
        assert env.seeds.tolist() == [int(state)] * B
        base_sig = [[] for _ in range(B)]
        done_dec = [-1] * B
        for d in range(env.max_dec):
            for i in range(B):
                if done_dec[i] < 0:  # signature of the pi0.5 chunk this member executes at decision d
                    base_sig[i].append(round(float(env.a_base[i, :env.E].double().sum()), 6))
            st = obs["states"].float().cpu()
            with torch.no_grad():
                mu, ls = pol(st)
            if eps_on:
                eps = torch.stack([torch.randn(R.ADIM, generator=torch.Generator().manual_seed(
                    h64("eps", int(state), h * B + i, d, rep))) for i in range(B)])
                u = mu + torch.exp(ls) * eps
            else:
                u = mu
            obs_l, r, te, tr, inf = env.chunk_step(u.detach()[:, None].to(env.device))
            obs = obs_l[0]
            dn = (te[:, 0] | tr[:, 0]).cpu()
            for i in range(B):
                if dn[i] and done_dec[i] < 0:
                    done_dec[i] = d + 1
            if all(x > 0 for x in done_dec):
                break
        once = env.success_once.cpu().tolist()
        for i in range(B):
            rows.append(dict(cond=cond, seed=int(state), slot=h * B + i, once=bool(once[i]), done_dec=done_dec[i],
                             base_sig=base_sig[i], res_abs=round(float(env.res_abs[i]) / max(done_dec[i], 1), 5)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="init")
    ap.add_argument("--name", default=None)
    ap.add_argument("--conds", default="A,B,C,D")
    ap.add_argument("--n_states", type=int, default=16)
    ap.add_argument("--repeat_d", type=int, default=0, help="also run D2 = D again on the first k states")
    ap.add_argument("--seed", type=int, default=60)
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--env_yaml", default=str(ENV_YAML), help="T063: pi0 alpha lives in vla_residual_robotwin_pi0.yaml")
    a = ap.parse_args()
    R.setup_env_vars()
    os.environ.setdefault("RT_CLEAR_CACHE_FREQ", "8")
    name = a.name or ("init" if a.policy == "init" else Path(a.policy).parts[-6])
    out = Path(a.out) / name
    out.mkdir(parents=True, exist_ok=True)
    pool = R.load_seeds("train")
    g = torch.Generator().manual_seed(a.seed)
    states = [pool[i] for i in torch.randperm(len(pool), generator=g)[:a.n_states].tolist()]
    pol = load_policy(a.policy)
    env = make_env(a.B, a.env_yaml)
    meta = dict(policy=a.policy, name=name, states=states, seed=a.seed, rep=a.rep, B=a.B, group=G,
                logstd=pol.actor_logstd.detach().flatten().tolist(), env_yaml=a.env_yaml,
                policy_base=R.POLICY, gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))
    mf = out / "meta.json"
    if mf.exists():
        old = json.loads(mf.read_text())
        assert old["states"] == states, "state list differs from an earlier invocation"
    mf.write_text(json.dumps(meta, indent=1))
    jobs = [(c, s) for c in a.conds.split(",") for s in states]
    jobs += [("D2", s) for s in states[:a.repeat_d]]
    t0 = time.time()
    for k, (c, s) in enumerate(jobs):
        tg = time.time()
        rows = run_group(env, pol, s, c, a.rep)
        with open(out / "episodes.jsonl", "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        free, tot = torch.cuda.mem_get_info()
        print(f"[t060-decomp] {name} {c} state {s} ({k + 1}/{len(jobs)}) once {sum(r['once'] for r in rows)}/8 "
              f"{time.time() - tg:.0f}s dev_used {(tot - free) >> 20} MiB total {time.time() - t0:.0f}s", flush=True)
    with open(out / "wall_s.txt", "a") as f:
        f.write(f"{a.conds} repeat_d={a.repeat_d} {time.time() - t0:.1f}\n")


if __name__ == "__main__":
    main()
