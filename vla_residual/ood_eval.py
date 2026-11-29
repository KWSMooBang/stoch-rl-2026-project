"""T047: OOD evaluation of residual policies on RLinf PutOnPlate25 variants (no training; single process, one GPU).

One process = one env (one ManiSkill scene + frozen pi0.5), every policy evaluated on the same 128 fixed episode ids
with the same pi0.5 noise (eval split: seeded by (episode id, decision)) -> paired across policies.
Policy action = MLP mean (RLinf mode="eval"); B0 = residual 0.
  ID  : PutOnPlateInScene25Main-v3, obj_set=train, T022 held-out 128 (same ids as all earlier numbers)
  OOD : <variant>, obj_set=test, 128 ids = first 128 distinct uniform draws in [0, total_num_trials), seed 47 (fixed per env)
usage: CUDA_VISIBLE_DEVICES=1 python -m vla_residual.ood_eval --env PutOnPlateInScene25Carrot-v1 --obj_set test \
           --policies b0=zero,grpo-s0=/path/full_weights.pt --out /outputs/StochRL/t047/raw
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from vla_residual import core as V
from vla_residual.validate import make_cfg

EID_SEED = 47


class MLP(nn.Module):
    """RLinf MLPPolicy actor (same layout as t045_stage1.MLP / RLinf full_weights.pt)."""

    def __init__(self, obs_dim=V.OBS_DIM, act_dim=V.ACT_DIM):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(obs_dim, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(),
                                      nn.Linear(256, 256), nn.Tanh())
        self.actor_mean = nn.Linear(256, act_dim)
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

    def forward(self, s):
        return self.actor_mean(self.backbone(s))


def load_policy(path):
    if path == "zero":
        return None
    m = MLP()
    sd = torch.load(path, map_location="cpu")
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not missing, f"missing keys {missing} (unexpected {unexpected})"
    return m.eval()


def fixed_eids(total, n):
    """First n distinct draws of uniform ids in [0, total) from a seed-47 generator (EEPose has 1.15e10 ids)."""
    g = torch.Generator().manual_seed(EID_SEED)
    out = []
    while len(out) < n:
        e = int(torch.randint(0, total, (1,), generator=g, dtype=torch.long))
        if e not in out:
            out.append(e)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--obj_set", default="test")
    ap.add_argument("--policies", required=True, help="name=path|zero[:zero_vlm],...")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pols = []
    for spec in a.policies.split(","):
        name, path = spec.split("=", 1)
        zv = path.endswith(":zero_vlm")
        pols.append((name, path.removesuffix(":zero_vlm"), zv))

    is_id = a.env == "PutOnPlateInScene25Main-v3" and a.obj_set == "train"
    t_build = time.time()
    # probe env (also builds the shared scene + pi0.5) to read total_num_trials
    cfg = make_cfg("eval", n_eval=a.n, env_id=a.env, obj_set=a.obj_set, eval_eids=None if is_id else [0])
    probe = V.ResidualVLAEnv(cfg, a.batch, 0, 1, None)
    total = probe.total
    eids = probe.heldout.tolist()[: a.n] if is_id else fixed_eids(total, a.n)
    info = dict(env=a.env, obj_set=a.obj_set, total_num_trials=total, n=len(eids), eids=eids,
                instruction_example=None, build_s=time.time() - t_build,
                control_mode=str(probe.inner.env.unwrapped.control_mode),
                action_space=[probe.lo.tolist(), probe.hi.tolist()])
    print(f"[t047] env={a.env} obj_set={a.obj_set} total={total} control={info['control_mode']}", flush=True)
    dev = probe.device

    for name, path, zv in pols:
        fn = out / f"{a.env}__{a.obj_set}__{name}.json"
        if fn.exists():
            print(f"[t047] skip {fn} (exists)", flush=True)
            continue
        pol = load_policy(path)
        if pol is not None:
            pol = pol.to(dev)
        cfg = make_cfg("eval", n_eval=a.n, env_id=a.env, obj_set=a.obj_set, zero_vlm=zv,
                       eval_eids=None if is_id else eids)
        env = V.ResidualVLAEnv(cfg, a.batch, 0, 1, None)
        rows, t0 = [], time.time()
        for b in range(0, len(eids), a.batch):
            env.heldout = torch.tensor(eids[b:b + a.batch])  # full reset -> exactly these ids (cursor 0)
            obs, _ = env.reset()
            if info["instruction_example"] is None:
                info["instruction_example"] = list(env.inner.instruction[:3])
            be = env.eids.clone()
            for d in range(V.T_DEC):
                with torch.no_grad():
                    u = torch.zeros(a.batch, V.ACT_DIM, device=dev) if pol is None else pol(obs["states"].to(dev))
                obs_l, r, te, tr, inf = env.chunk_step(u[:, None, :])
                obs = obs_l[-1]
            ep = inf[-1]["episode"]
            for i in range(a.batch):
                rows.append(dict(eid=int(be[i]), success_once=bool(ep["success_once"][i]),
                                 success_at_end=bool(ep["success_at_end"][i])))
            print(f"[t047] {a.env} {name} batch {b // a.batch} once {ep['success_once'].float().mean():.3f} "
                  f"end {ep['success_at_end'].float().mean():.3f} {time.time() - t0:.0f}s", flush=True)
        so = float(np.mean([r["success_once"] for r in rows]))
        se = float(np.mean([r["success_at_end"] for r in rows]))
        res = dict(policy=name, ckpt=path, zero_vlm=zv, env=a.env, obj_set=a.obj_set, n=len(rows),
                   success_once=so, success_at_end=se, wall_s=time.time() - t0, episodes=rows)
        fn.write_text(json.dumps(res))
        print(f"[t047] DONE {a.env} {name} once {so:.3f} end {se:.3f} ({res['wall_s']:.0f}s)", flush=True)
    info["peak_alloc_gb"] = torch.cuda.max_memory_allocated() / 1e9
    (out / f"{a.env}__{a.obj_set}__envinfo.json").write_text(json.dumps(info, default=str))


if __name__ == "__main__":
    main()
