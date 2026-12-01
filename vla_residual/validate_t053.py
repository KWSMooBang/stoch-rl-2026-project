"""T053 pre-training checks: privileged-state actor input (results -> /outputs/StochRL/t053/val/env.json).

obs_oracle=True appends core.oracle_vec(dist_progress(env)) = [10 (tcp - carrot) | 10 (carrot - plate) | grasp |
10 (carrot_z - plate_z)] (world frame, dm) to "states" at every decision-boundary obs.

One GPU process, real train-split env (32 envs, group 8, 2 rollouts, same seed + same u every run), then eval split:
  A off -> B on -> C off  (train)  ;  Ev on (eval split, 32 held-out episodes, 16 decisions, u = 0).
  (1) flag off == E2:  off obs have exactly OBS_DIM columns; inside B, at every boundary, re-running _obs() with the
      flag switched off gives states bitwise equal to B's states[:, :OBS_DIM] (so the first 2092 columns never depend
      on the flag); run-level agreement of states[:, :2092] / term / trunc / reward for A-C (run-to-run PhysX / pi0.5
      floor) vs B-C and A-B; rewards of all runs are sparse {0, 1}.
  (2) hand calculation: the 8 columns == a value recomputed from a different access path (evaluate()'s extra_stats
      carrot / plate positions, the arm controller's ee_pose, a per-env python loop over agent.is_grasping) at all
      17 boundary states x 64 episodes (train) and 17 x 32 (eval).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

OUT = Path("/outputs/StochRL/t053/val")
G, T = 8, 16


def hand_oracle(env):
    base = env.inner.env.unwrapped
    cp = base.extra_stats["extra_pos_carrot"].double().cpu().numpy()
    pp = base.extra_stats["extra_pos_plate"].double().cpu().numpy()
    tcp = base.agent.controller.controllers["arm"].ee_pose.p.double().cpu().numpy()
    E = base.num_envs
    g = np.zeros(E)
    for i in range(E):
        name = base.carrot_names[int(base.select_carrot_ids[i])]
        g[i] = float(base.agent.is_grasping(base.objs_carrot[name])[i])
    return np.concatenate([10 * (tcp - cp), 10 * (cp - pp), g[:, None], 10 * (cp[:, 2:3] - pp[:, 2:3])], 1)


def run(split, oracle, seed, n_roll, n_env=32):
    from vla_residual import core as V
    from vla_residual.validate import make_cfg

    if split == "train":
        cfg = make_cfg("train", auto_reset=False, ignore_term=False, group_size=G, obs_oracle=oracle)
    else:
        cfg = make_cfg("eval", n_eval=n_env, obs_oracle=oracle)
    cfg.seed = seed
    env = V.ResidualVLAEnv(cfg, n_env, 0, 1, None)
    gen = torch.Generator().manual_seed(seed + 17)
    std = math.exp(-1.5)
    out = dict(r=[], te=[], tr=[], obs=[], hand=[], toggle_eq=[], dims=set())

    def rec(st):
        out["dims"].add(int(st.shape[1]))
        if oracle:
            out["hand"].append(hand_oracle(env))
            env.obs_oracle = False
            st0 = env._obs()["states"].cpu()
            env.obs_oracle = True
            out["toggle_eq"].append(bool(st0.shape[1] == V.OBS_DIM and torch.equal(st0, st[:, :V.OBS_DIM])))

    for _ in range(n_roll):
        obs, _ = env.reset()
        oo, rr, tt, uu = [obs["states"].cpu()], [], [], []
        rec(oo[-1])
        for d in range(V.T_DEC):
            if split == "train":
                u = torch.randn(n_env, 1, V.ACT_DIM, generator=gen).to(env.device) * std
            else:
                u = torch.zeros(n_env, 1, V.ACT_DIM, device=env.device)
            o, r, te, tr, _ = env.chunk_step(u)
            oo.append(o[0]["states"].cpu()); rr.append(r[:, 0].cpu()); tt.append(te[:, 0].cpu()); uu.append(tr[:, 0].cpu())
            rec(oo[-1])
        out["obs"].append(torch.stack(oo)); out["r"].append(torch.stack(rr))
        out["te"].append(torch.stack(tt)); out["tr"].append(torch.stack(uu))
    del env
    torch.cuda.empty_cache()
    res = {k: torch.cat(out[k], 1) for k in ("obs", "r", "te", "tr")}
    res["dims"] = sorted(out["dims"])
    if oracle:
        res["hand"] = np.stack(out["hand"])  # [n_roll*17, E, 8]
        res["toggle_eq"] = out["toggle_eq"]
    return res


def agree(X, Y, D):
    return dict(obs_rows_first2092=float((X["obs"][..., :D] == Y["obs"][..., :D]).all(-1).float().mean()),
                term=float((X["te"] == Y["te"]).float().mean()), trunc=float((X["tr"] == Y["tr"]).float().mean()),
                reward=float((X["r"] == Y["r"]).float().mean()))


def oracle_check(R, D):
    code = R["obs"][..., D:].double().numpy()               # [17, n_roll*E, 8]
    n_roll = R["hand"].shape[0] // (T + 1)
    hand = np.concatenate(np.split(R["hand"], n_roll, axis=0), 1)  # [17, n_roll*E, 8]
    err = np.abs(code - hand)
    names = ["tcp-carrot_x", "tcp-carrot_y", "tcp-carrot_z", "carrot-plate_x", "carrot-plate_y", "carrot-plate_z", "grasp", "carrot_z-plate_z"]
    return dict(max_abs_err=float(err.max()), max_abs_err_per_col=dict(zip(names, err.reshape(-1, 8).max(0).tolist())),
                grasp_exact=bool(np.all(code[..., 6] == hand[..., 6])), n_states=int(code.shape[0] * code.shape[1]),
                grasp_frac=float(hand[..., 6].mean()),
                col_abs_median=dict(zip(names, np.median(np.abs(hand.reshape(-1, 8)), 0).tolist())),
                col_range=dict(zip(names, [[float(hand[..., i].min()), float(hand[..., i].max())] for i in range(8)])),
                ok=bool(err.max() < 1e-5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--n_roll", type=int, default=2)
    a = ap.parse_args()
    from vla_residual import core as V

    D = V.OBS_DIM
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    A = run("train", False, a.seed, a.n_roll)
    B = run("train", True, a.seed, a.n_roll)
    C = run("train", False, a.seed, a.n_roll)
    Ev = run("eval", True, a.seed, 1)
    res = dict(seed=a.seed, n_episodes=int(B["r"].shape[1]))
    res["dims"] = dict(A=A["dims"], B=B["dims"], C=C["dims"], Ev=Ev["dims"])
    res["off_dim_is_2092"] = A["dims"] == [D] and C["dims"] == [D]
    res["on_dim_is_2100"] = B["dims"] == [D + V.ORACLE_DIM] and Ev["dims"] == [D + V.ORACLE_DIM]
    res["toggle_first2092_bitwise"] = dict(train=bool(all(B["toggle_eq"])), eval=bool(all(Ev["toggle_eq"])),
                                           n=len(B["toggle_eq"]) + len(Ev["toggle_eq"]))
    res["rewards_sparse"] = bool(all(set(torch.unique(X["r"]).tolist()) <= {0.0, 1.0} for X in (A, B, C)))
    res["agree_A_C_off_off"] = agree(A, C, D)
    res["agree_B_C_on_off"] = agree(B, C, D)
    res["agree_A_B"] = agree(A, B, D)
    res["oracle_train"] = oracle_check(B, D)
    res["oracle_eval"] = oracle_check(Ev, D)
    res["train_success"] = dict(A=float(A["te"].any(0).float().mean()), B=float(B["te"].any(0).float().mean()),
                                C=float(C["te"].any(0).float().mean()))
    res["wall_s"] = round(time.time() - t0, 1)
    res["all_pass"] = bool(res["off_dim_is_2092"] and res["on_dim_is_2100"] and res["toggle_first2092_bitwise"]["train"]
                           and res["toggle_first2092_bitwise"]["eval"] and res["rewards_sparse"]
                           and res["oracle_train"]["ok"] and res["oracle_eval"]["ok"]
                           and res["oracle_train"]["grasp_exact"] and res["oracle_eval"]["grasp_exact"])
    (OUT / "env.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
