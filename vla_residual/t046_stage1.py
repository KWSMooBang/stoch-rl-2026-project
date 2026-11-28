"""T046 stage 1: exploration-width sweep of the initial residual log std (no training; single process, physical GPU 0).

Training regime of E2 (pi0.5 noise xi independent per env, residual noise on), policy = GRPO start (mu = 0) with the
per-dimension initial log std of each condition. Same train episode ids (T045 pick_eids, seed 45) and the same
residual standard-normal stream z for every condition (u = exp(log std) * z), so conditions are paired by state.
Outcome = success_once (the GRPO reward). Conditions (log std arm 6 dims / gripper):
  S15 -1.5/-1.5 (E2)   S20 -2.0/-2.0   S25 -2.5/-2.5   G30 -1.5/-3.0   S20G30 -2.0/-3.0
usage: vla_residual/t045_py.sh vla_residual.t046_stage1 --out /outputs/StochRL/t046/stage1 [--conds S15,S20]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from vla_residual import core as V
from vla_residual.t045_stage1 import load_policy, pick_eids, run_cond
from vla_residual.validate import make_cfg

CONDS = {"S15": (-1.5, -1.5), "S20": (-2.0, -2.0), "S25": (-2.5, -2.5), "G30": (-1.5, -3.0), "S20G30": (-2.0, -3.0)}


def logstd_vec(arm, grip):
    return [float(arm)] * 6 + [float(grip)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default="S15,S20,S25,G30,S20G30")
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
    meta = dict(eids=eids, batch=a.batch, seed=a.seed, conds={c: logstd_vec(*CONDS[c]) for c in a.conds.split(",")},
                gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), regime="A (xi independent + residual noise on), mu = 0")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    t0 = time.time()
    for c in a.conds.split(","):
        tc = time.time()
        pol = load_policy("init")
        with torch.no_grad():
            pol.actor_logstd.copy_(torch.tensor([logstd_vec(*CONDS[c])]))
        rows = run_cond(env, pol, "A", eids, a.batch, eps_seed=a.seed * 1000 + 1, save_dir=None)
        with open(out / "episodes.jsonl", "a") as f:
            for r in rows:
                r["cond"] = c
                f.write(json.dumps(r) + "\n")
        print(f"[t046] cond {c} done {time.time() - tc:.0f}s (total {time.time() - t0:.0f}s)", flush=True)
    (out / "wall_s.txt").write_text(f"{time.time() - t0:.1f}\n")


if __name__ == "__main__":
    main()
