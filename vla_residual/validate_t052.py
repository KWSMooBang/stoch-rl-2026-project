"""T052 pre-training checks: geometric distance progress (results -> /outputs/StochRL/t052/val/).

Progress (pre-registered): p(s) = [(1 - tanh 10 d_tcp) + g + g (1 - tanh 10 d_xy)] / 3, core.dist_progress.
  GRPO  score_mode=dist_final : R = 1 on success, 0.5 p(s_T) on failure (s_T = state after decision 16).
  PPO   pbrs.potential=dist   : r' = r + beta (gamma Phi(s') - Phi(s)), Phi = p, Phi(s') = 1 on success termination.

--mode env (GPU, one process; real train-split env, 32 envs, group 8, 2 rollouts, same seed + same u every run):
  A off -> B dist_final -> C off -> D pbrs dist beta 1 -> E pbrs dist beta 0.
  hand: at every decision boundary of B, p recomputed by hand from a different access path (evaluate()'s
        extra_stats carrot / plate position, the arm controller's ee_pose, per-env agent.is_grasping python loop)
        == core.dist_progress (max abs err) and == the env tracker for active slots.
  score: RLinf calculate_scores of B's rewards == closed form (1 | 0.5 p_hand(s_T)); success exactly 1.0;
        reward - sparse == 0 except the failure truncation step; train_episodes.jsonl score == closed form.
  default bitwise: A's rewards are exactly sparse; obs / term / trunc agreement A-B, B-C, A-C (run-to-run PhysX /
        pi0.5 nondeterminism ~2% of decisions is the floor, see memory); E (beta 0) rewards == sparse exactly.
  PPO: D's rewards == sparse + beta (gamma Phi' - Phi) with Phi from the hand calculation; table of success-step
        shaped reward and per-step |dPhi| vs the sparse 1.
  separation on these (train-noise) rollouts: p(s_T), max_t p by success / failure, failure categories.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from vla_residual import validate_t048 as V48

OUT = Path("/outputs/StochRL/t052/val")
G, T = 8, 16
GAMMA = 0.96


def hand_progress(env):
    """Independent p: positions from evaluate()'s extra_stats (written at the last sim step), TCP from the arm
    controller ee_pose (world), grasp by a per-env python loop over the selected carrot actor."""
    base = env.inner.env.unwrapped
    cp = base.extra_stats["extra_pos_carrot"].double().cpu().numpy()
    pp = base.extra_stats["extra_pos_plate"].double().cpu().numpy()
    tcp = base.agent.controller.controllers["arm"].ee_pose.p.double().cpu().numpy()
    fing = ((base.agent.finger1_link.pose.p + base.agent.finger2_link.pose.p) / 2).double().cpu().numpy()
    E = base.num_envs
    g = np.zeros(E)
    for i in range(E):
        name = base.carrot_names[int(base.select_carrot_ids[i])]
        g[i] = float(base.agent.is_grasping(base.objs_carrot[name])[i])
    d_tcp = np.linalg.norm(cp - tcp, axis=1)
    d_xy = np.linalg.norm(cp[:, :2] - pp[:, :2], axis=1)
    p = ((1 - np.tanh(10 * d_tcp)) + g + g * (1 - np.tanh(10 * d_xy))) / 3
    xy = d_xy <= (base.plate_bbox_world / 2).max(dim=1).values.double().cpu().numpy() + 0.01
    return dict(p=p, g=g, d_tcp=d_tcp, d_xy=d_xy, xy=xy, tcp_finger_mid=np.linalg.norm(tcp - fing, axis=1))


def run_train(extra, seed, n_roll, log_dir=None, hand=False):
    from vla_residual import core as V
    from vla_residual.validate import make_cfg

    cfg = make_cfg("train", auto_reset=False, ignore_term=False, group_size=G, **extra)
    cfg.seed = seed
    env = V.ResidualVLAEnv(cfg, 32, 0, 1, None)
    env.log_dir = log_dir
    gen = torch.Generator().manual_seed(seed + 17)
    std = math.exp(-1.5)  # t022 init_logstd
    out = dict(r=[], te=[], tr=[], obs=[], eids=[], ph=[], pc=[], pt=[], g=[], dxy=[], xy=[], tf=[], rinfo=[])
    for _ in range(n_roll):
        obs, _ = env.reset()
        out["eids"].append(env.eids.clone())
        rr, tt, uu, oo = [], [], [], [obs["states"].cpu()]
        ph, pc, pt, gg, dx, xy, tf, ri = [], [], [], [], [], [], [], []

        def rec():
            if hand:
                h = hand_progress(env)
                ph.append(h["p"]); gg.append(h["g"]); dx.append(h["d_xy"]); xy.append(h["xy"]); tf.append(h["tcp_finger_mid"])
                pc.append(V.dist_progress(env.inner)["p"].double().cpu().numpy())
                pt.append(env.dp["pT"].double().cpu().numpy() if env.dprog else np.zeros(32))
        rec()
        for d in range(V.T_DEC):
            u = torch.randn(env.num_envs, 1, V.ACT_DIM, generator=gen).to(env.device) * std
            o, r, te, tr, _ = env.chunk_step(u)
            rr.append(r[:, 0].cpu()); tt.append(te[:, 0].cpu()); uu.append(tr[:, 0].cpu()); oo.append(o[0]["states"].cpu())
            if env.pbrs is not None:
                ri.append({k: v.detach().cpu().clone() for k, v in env._last_rinfo.items()})
            rec()
        out["r"].append(torch.stack(rr)); out["te"].append(torch.stack(tt)); out["tr"].append(torch.stack(uu))
        out["obs"].append(torch.stack(oo))
        if hand:
            for k, v in (("ph", ph), ("pc", pc), ("pt", pt), ("g", gg), ("dxy", dx), ("xy", xy), ("tf", tf)):
                out[k].append(np.stack(v))   # [17, 32]
        out["rinfo"].append(ri)
    del env
    torch.cuda.empty_cache()
    res = {k: torch.cat(out[k], dim=0 if k == "eids" else 1) for k in ("r", "te", "tr", "obs", "eids")}
    if hand:
        for k in ("ph", "pc", "pt", "g", "dxy", "xy", "tf"):
            res[k] = np.concatenate(out[k], 1)   # [17, 64]
    res["rinfo"] = out["rinfo"]
    return res


def agree(X, Y):
    return dict(term=float((X["te"] == Y["te"]).float().mean()), trunc=float((X["tr"] == Y["tr"]).float().mean()),
                obs_rows=float((X["obs"] == Y["obs"]).all(-1).float().mean()),
                eids_equal=bool(torch.equal(X["eids"], Y["eids"])))


def qs(x):
    x = np.asarray(x, float)
    if not len(x):
        return None
    return dict(n=int(len(x)), mean=float(x.mean()), p10=float(np.percentile(x, 10)), p25=float(np.percentile(x, 25)),
                median=float(np.median(x)), p75=float(np.percentile(x, 75)), p90=float(np.percentile(x, 90)),
                max=float(x.max()))


def fail_categories(pT, gT, gever, xyT):
    cats = {"never_grasped": (~gever), "grasped_lost": gever & ~gT, "grasped_T_off_plate": gT & ~xyT,
            "grasped_T_over_plate": gT & xyT}
    return {k: dict(n=int(m.sum()), pT=qs(pT[m])) for k, m in cats.items()}


def mode_env(seed=3, n_roll=2):
    t0 = time.time()
    res = dict(seed=seed)
    logd = OUT / "env_dist_logs"
    logd.mkdir(parents=True, exist_ok=True)
    for f in logd.glob("*.jsonl"):
        f.unlink()
    A = run_train({}, seed, n_roll)
    B = run_train(dict(score_mode="dist_final"), seed, n_roll, log_dir=str(logd), hand=True)
    C = run_train({}, seed, n_roll)
    pb1 = dict(potential="dist", beta=1.0, gamma=GAMMA, phi_term=1.0)
    D = run_train(dict(pbrs=pb1), seed, n_roll, hand=True)
    E = run_train(dict(pbrs=dict(pb1, beta=0.0)), seed, n_roll)
    nb = int(B["r"].shape[1])
    res["n_episodes"] = nb
    # ---- hand calculation vs code
    res["hand_vs_code_max_abs_err"] = float(np.abs(B["ph"] - B["pc"]).max())
    fdB = V48.first_done(B["te"], B["tr"])                      # 0-based decision of the first done
    act = np.arange(T + 1)[:, None] <= (np.asarray(fdB)[None] + 1)   # states 0..first_done+1 are active
    res["hand_vs_tracker_active_max_abs_err"] = float(np.abs(B["ph"] - B["pt"])[act].max())
    res["hand_ok"] = res["hand_vs_code_max_abs_err"] < 1e-5 and res["hand_vs_tracker_active_max_abs_err"] < 1e-5
    res["tcp_link_vs_finger_midpoint_m"] = qs(B["tf"].reshape(-1))
    res["p_range_all_states"] = dict(min=float(B["ph"].min()), max=float(B["ph"].max()))
    res["p_lt_1"] = bool(B["ph"].max() < 1.0)
    # initial state identical within a group (same episode id)
    p0 = B["ph"][0].reshape(-1, G)
    res["p0_group_max_spread"] = float((p0.max(1) - p0.min(1)).max())
    # ---- GRPO score
    sc, _, _ = V48.rlinf_scores(B["r"].numpy(), (B["te"] | B["tr"]).numpy())
    sc = sc.numpy()
    succ = np.array([bool(B["te"][fdB[b], b]) for b in range(nb)])
    pT_hand = B["ph"][T]                                         # state after decision 16
    cf = np.where(succ, 1.0, 0.5 * pT_hand)
    res["score_max_abs_err"] = float(np.abs(sc - cf).max())
    res["score_match"] = res["score_max_abs_err"] < 1e-6
    res["success_score_exactly_1"] = bool(np.all(sc[succ] == 1.0))
    res["fail_score_lt_0p5"] = bool(np.all(sc[~succ] < 0.5))
    sparse = torch.zeros_like(B["r"])
    for b in range(nb):
        if succ[b]:
            sparse[fdB[b], b] = 1.0
    extra = (B["r"] - sparse).numpy()
    exp_extra = np.zeros_like(extra)
    for b in range(nb):
        if not succ[b]:
            exp_extra[T - 1, b] = 0.5 * pT_hand[b]
    res["payout_max_abs_err"] = float(np.abs(extra - exp_extra).max())
    res["payout_ok"] = res["payout_max_abs_err"] < 1e-6
    rows = [json.loads(l) for l in open(logd / "train_episodes.jsonl")]
    res["log_rows"] = len(rows)
    res["log_score_match"] = bool(len(rows) == nb and np.allclose(np.sort([r["score"] for r in rows]), np.sort(cf),
                                                                  atol=1e-5))
    res["zero_adv_frac_sparse"] = float((succ.reshape(-1, G).std(1) == 0).mean())
    res["zero_adv_frac_dist"] = float((sc.reshape(-1, G).std(1) == 0).mean())
    res["train_success_B"] = float(succ.mean())
    # ---- separation (train-noise rollouts, B)
    pmax = np.array([B["ph"][: fdB[b] + 2, b].max() for b in range(nb)])
    gT = B["g"][T] > 0
    gever = np.array([B["g"][: fdB[b] + 2, b].max() > 0 for b in range(nb)])
    res["separation_train_rollouts"] = dict(
        success=dict(pT=qs(pT_hand[succ]), pmax=qs(pmax[succ])), fail=dict(pT=qs(pT_hand[~succ]), pmax=qs(pmax[~succ]),
                                                                           score=qs(0.5 * pT_hand[~succ])),
        fail_categories=fail_categories(pT_hand[~succ], gT[~succ], gever[~succ], B["xy"][T][~succ].astype(bool)))
    # ---- default (E2) path
    res["A_reward_is_sparse"] = bool(set(torch.unique(A["r"]).tolist()) <= {0.0, 1.0})
    res["E_beta0_reward_is_sparse"] = bool(set(torch.unique(E["r"]).tolist()) <= {0.0, 1.0})
    res["agree_A_B"] = agree(A, B); res["agree_B_C"] = agree(B, C); res["agree_A_C"] = agree(A, C)
    res["agree_A_E"] = agree(A, E); res["agree_D_E"] = agree(D, E)
    # ---- PPO PBRS (D): reward == sparse + beta (gamma Phi' - Phi), Phi from the hand calculation
    fdD = V48.first_done(D["te"], D["tr"])
    succD = np.array([bool(D["te"][fdD[b], b]) for b in range(nb)])
    exp_r = np.zeros((T, nb))
    for b in range(nb):
        for t in range(fdD[b] + 1):
            term = bool(D["te"][t, b])
            phn = 1.0 if term else D["ph"][t + 1, b]
            exp_r[t, b] = float(term) + 1.0 * (GAMMA * phn - D["ph"][t, b])
    res["ppo_shaped_max_abs_err"] = float(np.abs(D["r"].numpy() - exp_r).max())
    res["ppo_shaped_ok"] = res["ppo_shaped_max_abs_err"] < 1e-5
    tail = np.arange(T)[:, None] > np.asarray(fdD)[None]
    res["ppo_tail_reward_zero"] = bool(np.all(D["r"].numpy()[tail] == 0))
    s_steps = [D["r"][fdD[b], b].item() for b in range(nb) if succD[b]]
    dphi = [D["ph"][t + 1, b] - D["ph"][t, b] for b in range(nb) for t in range(fdD[b] + 1)
            if not bool(D["te"][t, b])]
    shp_nonterm = [exp_r[t, b] for b in range(nb) for t in range(fdD[b] + 1) if not bool(D["te"][t, b])]
    ep_shp = [float(sum(exp_r[t, b] - float(D["te"][t, b]) for t in range(fdD[b] + 1))) for b in range(nb)]
    res["ppo_table"] = dict(
        sparse_success_reward=1.0,
        success_step_shaped_reward=qs(s_steps),
        success_step_phi_before=qs([D["ph"][fdD[b], b] for b in range(nb) if succD[b]]),
        nonterminal_dphi=qs(dphi), nonterminal_abs_dphi=qs(np.abs(dphi)),
        nonterminal_shaped_reward=qs(shp_nonterm),
        episode_shaping_sum_success=qs([e for e, s in zip(ep_shp, succD) if s]),
        episode_shaping_sum_fail=qs([e for e, s in zip(ep_shp, succD) if not s]),
        train_success_D=float(succD.mean()))
    res["wall_s"] = round(time.time() - t0, 1)
    res["all_pass"] = bool(res["hand_ok"] and res["p_lt_1"] and res["score_match"] and res["success_score_exactly_1"]
                           and res["fail_score_lt_0p5"] and res["payout_ok"] and res["log_score_match"]
                           and res["A_reward_is_sparse"] and res["E_beta0_reward_is_sparse"]
                           and res["ppo_shaped_ok"] and res["ppo_tail_reward_zero"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["env"], default="env")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res = mode_env()
    (OUT / f"{a.mode}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
