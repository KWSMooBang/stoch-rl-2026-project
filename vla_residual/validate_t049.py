"""T049 pre-training checks: max-V score GRPO (results -> /outputs/StochRL/t049/val/).

Score (human instruction 2026-11-29, as given; no coefficient / smoothing / lambda):
    R_i = 1                              if the episode succeeds
          max_{t=1..16} V_hat_end(s_t)   otherwise
Implemented in ResidualVLAEnv._vmax_score (vhat_score=True, vhat_score_mode="max") as per-decision rewards whose
undiscounted sum up to the first done (= RLinf calculate_scores) equals R_i: running-max increments M_t - M_{t-1} on
non-success decisions, 1 - M_{k-1} on the success decision k.

  --mode unit  (CPU)  synthetic trajectories through the env's own _vhat_score/_vmax_score + RLinf
                      calculate_scores / compute_grpo_advantages:
                      archetypes (early/late success, fail with a one-frame spike, fail flat, fail low) == closed form;
                      400 random trajectories: score == closed form, GRPO adv == z-score, broadcast + mask;
                      success > fail always (V_hat_end < 1: Platt sigmoid, max over all 802,816 x 16 cached values);
                      failures ranked exactly by max V; eval split reward unchanged + vs_vmax log; mean mode
                      (T048) still == its closed form (regression).
  --mode env   (GPU)  real train-split env (32 envs, group 8, 2 rollouts, same seed + same u): off -> max -> off.
                      RLinf score of the max-run rewards == closed form from independently computed V_hat_end and the
                      success decision; train_episodes.jsonl vs_score == same; reward - sparse == expected payout;
                      dynamics on vs off (as T048); zero-adv group fraction sparse vs max score.
  Held-out V_hat_end vs T036: unchanged code path (vs_pot, feat_raw) from T048 -> /outputs/StochRL/t048/val/heldout.json
  (1024 decisions bitwise equal) is reused, not re-run.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from vla_residual import validate_t048 as V48

OUT = Path("/outputs/StochRL/t049/val")
G, T = 8, 16


def q(v):
    """the env's 2^-20 floor grid (core.VMAX_Q)"""
    return np.floor(np.asarray(v, np.float32) * np.float32(2 ** 20)) / np.float32(2 ** 20)


def closed_form(succ_k, v):
    return 1.0 if succ_k else float(np.max(v))


def stub(B, split="train", mode="max", lam=0.5):
    from vla_residual.core import ResidualVLAEnv

    s = SimpleNamespace(vscore=dict(lam=lam, mode=mode), max_dec=T, split=split,
                        vs_psum=torch.zeros(B), vs_vsum=torch.zeros(B), vs_n=torch.zeros(B, dtype=torch.long),
                        vs_vmax=torch.zeros(B), vs_ended=torch.zeros(B, dtype=torch.bool),
                        dec=torch.zeros(B, dtype=torch.long), success_once=torch.zeros(B, dtype=torch.bool))
    for f in ("_vhat_score", "_vmax_score", "_vs_score_vec", "_vs_row"):
        setattr(s, f, getattr(ResidualVLAEnv, f).__get__(s))
    return s


def simulate(succ_k, V, split="train", ignore_term=False, mode="max"):
    """Same step order as ResidualVLAEnv.chunk_step (see validate_t048.simulate)."""
    B = len(succ_k)
    s = stub(B, split, mode)
    R, D, S = [], [], []
    for t in range(T):
        v = torch.as_tensor(V[:, t]).float()
        p = torch.where(s.success_once, torch.ones_like(v), v)
        s.dec += 1
        succ_any = torch.as_tensor([k > 0 and t + 1 >= k for k in succ_k])
        newly = succ_any & ~s.success_once
        reward = newly.float()
        s.success_once |= succ_any
        term = torch.zeros(B, dtype=torch.bool) if ignore_term else newly.clone()
        trunc = (s.dec >= T) & ~term
        dones = term | trunc
        S.append(reward.clone())
        reward = s._vhat_score(reward, term, dones, v, p)
        R.append(reward); D.append(dones)
    return torch.stack(R), torch.stack(D), torch.stack(S), s


def mode_unit():
    rng = np.random.default_rng(0)
    res = {}
    ramp = np.linspace(0.3, 0.9, T)
    spike = np.full(T, 0.1); spike[7] = 0.95   # one-frame spike (pre-registered hacking risk 1)
    V = np.stack([ramp, ramp, spike, np.full(T, 0.5), np.full(T, 0.05)]).astype(np.float32)
    ks = [4, 13, 0, 0, 0]
    names = ["early_success(k=4)", "late_success(k=13)", "fail_spike(0.1, one frame 0.95)", "fail_flat(0.5)",
             "fail_low(0.05)"]
    R, D, S, s = simulate(ks, V)
    sc, _, _ = V48.rlinf_scores(R.numpy(), D.numpy(), group_size=5)
    cf = [closed_form(k, q(V[i])) for i, k in enumerate(ks)]
    res["archetypes"] = {n: dict(rlinf=float(sc[i]), closed=cf[i], log_row=s._vs_row(i))
                         for i, n in enumerate(names)}
    res["archetype_match"] = bool(np.allclose(sc.numpy(), cf, atol=1e-6))
    res["archetype_log_row_match"] = bool(np.allclose([s._vs_row(i)["vs_score"] for i in range(5)], cf, atol=1e-6))
    res["archetype_order_ok"] = bool(sc[0] == sc[1] == 1.0 and sc[1] > sc[2] > sc[3] > sc[4])
    res["note_early_equals_late"] = "max mode gives every success 1 (no speed term, as instructed)"
    # random: 400 trajectories = 50 groups of 8, V in [0, 1)
    nb = 400
    ks_r = [int(k) for k in rng.choice(np.arange(0, T + 1), nb, p=[0.4] + [0.6 / T] * T)]
    V_r = rng.uniform(0, 1, (nb, T)).astype(np.float32)
    V_r[:40] = np.minimum(V_r[:40] + 0.6, 0.999)   # some near-1 failures (pre-registered risk 2)
    R2, D2, S2, s2 = simulate(ks_r, V_r)
    sc2, adv2, lm2 = V48.rlinf_scores(R2.numpy(), D2.numpy())
    cf2 = np.array([closed_form(k, q(V_r[i])) for i, k in enumerate(ks_r)])
    err = float(np.abs(sc2.numpy() - cf2).max())
    g = torch.as_tensor(cf2).reshape(-1, G)
    a_ref = ((g - g.mean(1, keepdim=True)) / (g.std(1, keepdim=True) + 1e-6)).reshape(-1)
    adv_first = adv2[0, :, 0].double()
    lm = lm2[:, :, 0]
    res.update(random_max_abs_err=err, random_match=err < 1e-6,
               grpo_adv_max_abs_err=float((adv_first - a_ref).abs().max()),
               grpo_adv_match=bool((adv_first - a_ref).abs().max() < 1e-4),
               adv_broadcast_masked=bool(all(torch.allclose(adv2[:, b, 0][lm[:, b]],
                                                            adv_first[b].float().expand(int(lm[:, b].sum())), atol=1e-6)
                                             for b in range(nb))),
               log_rows_match=bool(np.allclose([s2._vs_row(i)["vs_score"] for i in range(nb)], cf2, atol=1e-6)))
    succ = np.array([k > 0 for k in ks_r])
    sc2n = sc2.numpy()
    res["success_score_exactly_1"] = bool(np.all(sc2n[succ] == 1.0))
    res["fail_score_exactly_q_max"] = bool(np.all(sc2n[~succ] == q(V_r[~succ]).max(1)))
    res["all_success_groups_adv_exact_0"] = bool(all(float(adv_first[gi * G:(gi + 1) * G].abs().max()) == 0.0
                                                     for gi in range(nb // G) if succ[gi * G:(gi + 1) * G].all()))
    res["success_min_score"] = float(sc2n[succ].min())
    res["fail_max_score"] = float(sc2n[~succ].max())
    res["success_gt_fail_random"] = bool(sc2n[succ].min() > sc2n[~succ].max())
    # failures ranked exactly by their max V_hat (ties impossible with continuous V)
    vmax_f = V_r[~succ].max(1)
    res["fail_rank_by_max"] = bool(np.array_equal(np.argsort(sc2n[~succ], kind="stable"),
                                                  np.argsort(vmax_f, kind="stable")))
    # pairwise within every group: fail i > fail j  <=>  max V_i > max V_j
    ok = True
    for gi in range(nb // G):
        idx = [i for i in range(gi * G, (gi + 1) * G) if not succ[i]]
        for a in idx:
            for b in idx:
                if a != b and (sc2n[a] > sc2n[b]) != (V_r[a].max() > V_r[b].max()):
                    ok = False
    res["fail_pairwise_in_group_by_max"] = ok
    # V_hat_end < 1 strictly: Platt sigmoid output; max over every cached value and over the eval check
    va = np.load("/outputs/StochRL/t036/vhat_end_all.npz")
    vmax_all = float(np.max(va["vhat_end"]))
    res["vhat_end_all_max"] = vmax_all
    res["vhat_lt_1"] = vmax_all < 1.0
    # negative payouts on the success decision are allowed (RLinf only sums): check the sign pattern once
    res["success_decision_payout_example"] = float(R[3, 0])   # early success k=4: 1 - max(ramp[:3])
    # eval split: reward unchanged; vs_vmax = max over the 16 decisions
    R4, _, S4, s4 = simulate(ks_r[:64], V_r[:64], split="eval", ignore_term=True)
    res["eval_reward_unchanged"] = bool(torch.equal(R4, S4))
    res["eval_vmax_logging"] = bool(np.allclose([s4._vs_row(i)["vs_vmax"] for i in range(64)],
                                                q(V_r[:64]).max(1), atol=1e-6))
    # T048 mean mode unchanged (regression): closed form of T048
    R6, D6, _, _ = simulate(ks_r, V_r, mode="mean")
    sc6, _, _ = V48.rlinf_scores(R6.numpy(), D6.numpy())
    cf6 = np.array([V48.closed_form(k, V_r[i]) for i, k in enumerate(ks_r)])
    res["mean_mode_regression"] = bool(np.abs(sc6.numpy() - cf6).max() < 1e-5)
    zs = float((torch.as_tensor(succ.astype(float)).reshape(-1, G).std(1) == 0).float().mean())
    res["zero_adv_frac_random"] = dict(sparse=zs, max_score=float((g.std(1) == 0).float().mean()))
    # a forced all-success group (8 different success decisions, random V): adv exactly 0
    Rz, Dz, _, _ = simulate(list(range(2, 2 + G)), V_r[:G])
    scz, advz, _ = V48.rlinf_scores(Rz.numpy(), Dz.numpy())
    res["forced_all_success_group"] = dict(scores_all_1=bool(torch.all(scz == 1.0)), adv_absmax=float(advz.abs().max()))
    res["forced_all_success_adv0"] = bool(torch.all(scz == 1.0) and float(advz.abs().max()) == 0.0)
    keys = ["success_score_exactly_1", "fail_score_exactly_q_max", "forced_all_success_adv0", "archetype_match", "archetype_log_row_match", "archetype_order_ok", "random_match", "grpo_adv_match",
            "adv_broadcast_masked", "log_rows_match", "success_gt_fail_random", "fail_rank_by_max",
            "fail_pairwise_in_group_by_max", "vhat_lt_1", "eval_reward_unchanged", "eval_vmax_logging",
            "mean_mode_regression"]
    res["all_pass"] = all(res[k] for k in keys)
    return res


def run_train(mode, seed, n_roll, log_dir=None):
    """mode None -> flag off (E2); 'max' -> T049 score. Same as validate_t048.run_train otherwise."""
    import math

    from vla_residual import core as V
    from vla_residual.gate import PRED_ROOT
    from vla_residual.potential import Potential
    from vla_residual.validate import make_cfg

    extra = dict(vhat_score=mode is not None, vhat_score_mode=mode or "mean")
    cfg = make_cfg("train", auto_reset=False, ignore_term=False, group_size=G, **extra)
    cfg.seed = seed
    env = V.ResidualVLAEnv(cfg, 32, 0, 1, None)
    env.log_dir = log_dir
    pot = Potential("vla", device=env.device, root=PRED_ROOT["end"])
    gen = torch.Generator().manual_seed(seed + 17)
    std = math.exp(-1.5)
    out = dict(r=[], te=[], tr=[], v=[], obs=[], eids=[])
    for _ in range(n_roll):
        obs, _ = env.reset()
        out["eids"].append(env.eids.clone())
        rr, tt, uu, vv, oo = [], [], [], [], [obs["states"].cpu()]
        for d in range(V.T_DEC):
            vv.append(pot(feat_raw=env.feat_raw).cpu())
            u = torch.randn(env.num_envs, 1, V.ACT_DIM, generator=gen).to(env.device) * std
            o, r, te, tr, _ = env.chunk_step(u)
            rr.append(r[:, 0].cpu()); tt.append(te[:, 0].cpu()); uu.append(tr[:, 0].cpu()); oo.append(o[0]["states"].cpu())
        out["r"].append(torch.stack(rr)); out["te"].append(torch.stack(tt)); out["tr"].append(torch.stack(uu))
        out["v"].append(torch.stack(vv)); out["obs"].append(torch.stack(oo))
    del env
    torch.cuda.empty_cache()
    return {k: torch.cat(v, dim=0 if k == "eids" else 1) for k, v in out.items()}


def mode_env(seed=3, n_roll=2):
    t0 = time.time()
    logd = OUT / "env_on_logs"
    logd.mkdir(parents=True, exist_ok=True)
    for f in logd.glob("*.jsonl"):
        f.unlink()
    A = run_train(None, seed, n_roll)
    Bm = run_train("max", seed, n_roll, log_dir=str(logd))
    C2 = run_train(None, seed, n_roll)
    res = dict(seed=seed, n_episodes=int(Bm["r"].shape[1]))
    sc, _, _ = V48.rlinf_scores(Bm["r"].numpy(), (Bm["te"] | Bm["tr"]).numpy())
    fd = V48.first_done(Bm["te"], Bm["tr"])
    ks = [int(fd[b]) + 1 if bool(Bm["te"][fd[b], b]) else 0 for b in range(Bm["r"].shape[1])]
    vq = q(Bm["v"].numpy())   # env floors V_hat_end to 2^-20 (|diff| < 1e-6)
    cf = np.array([closed_form(k, vq[:, b]) for b, k in enumerate(ks)])
    cf_raw = np.array([closed_form(k, Bm["v"][:, b].numpy()) for b, k in enumerate(ks)])
    res["score_max_abs_err"] = float(np.abs(sc.numpy() - cf).max())
    res["score_max_abs_err_vs_unquantized"] = float(np.abs(sc.numpy() - cf_raw).max())
    res["score_match"] = res["score_max_abs_err"] < 1e-6
    res["success_score_exactly_1"] = bool(np.all(sc.numpy()[np.array(ks) > 0] == 1.0))
    rows = [json.loads(l) for l in open(logd / "train_episodes.jsonl")]
    res["log_rows"] = len(rows)
    res["log_vs_score_match"] = bool(len(rows) == len(cf) and
                                     np.allclose(np.sort([r["vs_score"] for r in rows]), np.sort(cf), atol=1e-5))
    # expected per-decision payout
    sparse = (Bm["te"] & (torch.arange(T)[:, None] <= torch.as_tensor(fd)[None])).float()
    exp_r = torch.zeros_like(Bm["r"])
    for b, k in enumerate(ks):
        m = 0.0
        for t in range(int(fd[b]) + 1):
            if k and t == k - 1:
                exp_r[t, b] = 1.0 - m
            else:
                mn = max(m, float(vq[t, b])); exp_r[t, b] = mn - m; m = mn
    res["payout_max_abs_err"] = float((Bm["r"] - exp_r).abs().max())
    res["payout_ok"] = res["payout_max_abs_err"] < 1e-6

    def agree(X, Y):
        return dict(term=float((X["te"] == Y["te"]).float().mean()), trunc=float((X["tr"] == Y["tr"]).float().mean()),
                    obs_rows=float((X["obs"] == Y["obs"]).all(-1).float().mean()),
                    eids_equal=bool(torch.equal(X["eids"], Y["eids"])))
    res["agree_off_max"] = agree(A, Bm)
    res["agree_max_off2"] = agree(Bm, C2)
    res["agree_off_off2"] = agree(A, C2)
    res["off_reward_is_sparse"] = bool(set(torch.unique(A["r"]).tolist()) <= {0.0, 1.0})
    succ = np.array([k > 0 for k in ks])
    res["train_success_max_run"] = float(succ.mean())
    res["zero_adv_frac_sparse"] = float((torch.as_tensor(succ.astype(float)).reshape(-1, G).std(1) == 0).float().mean())
    res["zero_adv_frac_max_score"] = float((sc.reshape(-1, G).std(1) == 0).float().mean())
    fv = cf[~succ]
    res["fail_max_v"] = dict(n=int(len(fv)), median=float(np.median(fv)) if len(fv) else None,
                             p90=float(np.percentile(fv, 90)) if len(fv) else None,
                             frac_gt_0p5=float((fv > 0.5).mean()) if len(fv) else None,
                             gap_to_1_median=float(np.median(1 - fv)) if len(fv) else None)
    res["success_gt_fail"] = bool(len(fv) == 0 or not succ.any() or cf[succ].min() > fv.max())
    res["wall_s"] = round(time.time() - t0, 1)
    res["all_pass"] = bool(res["score_match"] and res["success_score_exactly_1"] and res["log_vs_score_match"] and res["payout_ok"]
                           and res["off_reward_is_sparse"] and res["success_gt_fail"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["unit", "env"], required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(unit=mode_unit, env=mode_env)[a.mode]()
    (OUT / f"{a.mode}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
