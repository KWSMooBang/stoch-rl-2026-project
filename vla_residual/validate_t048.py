"""T048 pre-training checks: V_hat score GRPO (results -> /outputs/StochRL/t048/val/).

Score (pre-registered):  R_i = 1[success] + lambda/16 sum_{t=1..16} p_t,
                         p_t = 1 if success happened before decision t, else V_hat_end(s_t)   (lambda = 0.5)
Implemented in ResidualVLAEnv._vhat_score as per-decision rewards whose undiscounted sum up to the first done (what
RLinf calculate_scores computes) equals R_i.

  --mode unit   (CPU)  synthetic trajectories (early success / late success / fail + high V / fail + low V) through
                       the env's own _vhat_score + RLinf calculate_scores / compute_grpo_advantages:
                       score == closed form, ordering early > late > fail-high > fail-low, flag-off reward unchanged.
                       Also: Potential(V_hat_end) Platt step reproduces vhat_end_all.npz from its raw column.
  --mode env    (GPU)  real train-split ResidualVLAEnv (32 envs, group 8, 2 rollout epochs, GRPO initial noise
                       log-std -1.5, same seed + same u): off -> on -> off.
                       (a) RLinf score of the on-run rewards == closed form from independently computed V_hat_end of
                           every decision state and the success decision;  train_episodes.jsonl vs_score == same.
                       (b) on vs off: terminations / truncations / observations agree as much as off vs off (PhysX
                           floor); on-run reward - sparse reward == lambda/16 (p_t + tail) exactly.
                       (c) zero-advantage group fraction sparse vs score.
  --mode heldout (GPU) eval split, residual 0, first 64 held-out ids: env V_hat_end per (eid, decision) vs T036
                       /outputs/StochRL/t036/val/b0_gates.parquet (v_end, same ids / noise seeding, GPU 0).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

OUT = Path("/outputs/StochRL/t048/val")
G = 8
LAM = 0.5
T = 16


def closed_form(succ_k, v, lam=LAM, T=T):
    """succ_k: 1-based success decision or 0 (fail); v: [T] V_hat_end of the decision states."""
    if succ_k:
        return 1.0 + lam / T * (float(np.sum(v[:succ_k])) + (T - succ_k))
    return lam / T * float(np.sum(v))


def rlinf_scores(rew, dones, group_size=G):
    """rew [n_steps, bsz], dones [n_steps, bsz] (per step). RLinf layout: dones has n_steps + 1 rows (row 0 = start)."""
    from rlinf.algorithms.registry import calculate_adv_and_returns
    from rlinf.algorithms.utils import calculate_scores, preprocess_embodied_advantages_inputs
    from rlinf.utils.metric_utils import compute_loss_mask

    r = torch.as_tensor(rew).float()[:, :, None]
    d = torch.cat([torch.zeros(1, r.shape[1], dtype=torch.bool), torch.as_tensor(dones).bool()], 0)[:, :, None]
    loss_mask, loss_mask_sum = compute_loss_mask(d)
    kw = dict(task_type="embodied", adv_type="grpo", rewards=r, dones=d, values=None, num_action_chunks=1,
              gamma=0.96, gae_lambda=0.95, group_size=group_size, reward_type="action_level", loss_mask=loss_mask,
              loss_mask_sum=loss_mask_sum, advantage_mode=None)
    k2 = calculate_scores(**preprocess_embodied_advantages_inputs(**dict(kw)))
    scores = k2["rewards"].reshape(-1)
    adv = calculate_adv_and_returns(**dict(kw))["advantages"]
    return scores, adv, loss_mask


# ------------------------------------------------------------------ unit (CPU)
def stub(B, split="train", lam=LAM):
    from vla_residual.core import ResidualVLAEnv

    s = SimpleNamespace(vscore=dict(lam=lam), max_dec=T, split=split,
                        vs_psum=torch.zeros(B), vs_vsum=torch.zeros(B), vs_n=torch.zeros(B, dtype=torch.long),
                        vs_ended=torch.zeros(B, dtype=torch.bool), dec=torch.zeros(B, dtype=torch.long),
                        success_once=torch.zeros(B, dtype=torch.bool))
    s._vhat_score = ResidualVLAEnv._vhat_score.__get__(s)
    s._vs_row = ResidualVLAEnv._vs_row.__get__(s)
    return s


def simulate(succ_k, V, split="train", ignore_term=False, lam=LAM):
    """Mimics ResidualVLAEnv.chunk_step's order (auto_reset False): p from success_once before the step, dec += 1,
    newly / term / trunc, then _vhat_score.  succ_k[b] = decision at which success first becomes true (0 = never)."""
    B = len(succ_k)
    s = stub(B, split, lam)
    R, D, S = [], [], []
    for t in range(T):
        v = torch.as_tensor(V[:, t]).float()
        p = torch.where(s.success_once, torch.ones_like(v), v)
        s.dec += 1
        succ_any = torch.as_tensor([k > 0 and t + 1 >= k for k in succ_k])  # success flag stays on once reached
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
    # four pre-registered archetypes. The two successes share one V_hat path (ramp 0.3 -> 0.9, as a progressing
    # episode); failures: V_hat 0.8 constant (looks good, never succeeds) / 0.05.
    ramp = np.linspace(0.3, 0.9, T)
    V = np.stack([ramp, ramp, np.full(T, 0.8), np.full(T, 0.05)]).astype(np.float32)
    ks = [4, 13, 0, 0]
    names = ["early_success(k=4,ramp)", "late_success(k=13,ramp)", "fail_high_V(0.8)", "fail_low_V(0.05)"]
    R, D, S, s = simulate(ks, V)
    sc, _, _ = rlinf_scores(R.numpy(), D.numpy(), group_size=4)
    cf = [closed_form(k, V[i]) for i, k in enumerate(ks)]
    res["archetypes"] = {n: dict(rlinf=float(sc[i]), closed=cf[i], log_row=s._vs_row(i)["vs_score"]) for i, n in enumerate(names)}
    order_ok = bool(sc[0] > sc[1] > sc[2] > sc[3])
    match_ok = bool(np.allclose(sc.numpy(), cf, atol=1e-5))
    row_ok = bool(np.allclose([s._vs_row(i)["vs_score"] for i in range(4)], cf, atol=1e-5))
    # ordering must hold for ANY V in [0,1]: success >= 1 > lambda >= fail;  early vs late with same V path
    worst_succ = 1.0 + LAM / T * (T - T)  # success at k = T, all V = 0 -> 1.0 (+ lam/T * v_T >= 0)
    best_fail = LAM
    # random trajectories (64 x 50 groups of 8): RLinf score == closed form; GRPO adv == z-score of closed form
    nb = 400
    ks_r = [int(k) for k in rng.choice(np.arange(0, T + 1), nb, p=[0.4] + [0.6 / T] * T)]
    V_r = rng.uniform(0, 1, (nb, T)).astype(np.float32)
    R2, D2, S2, s2 = simulate(ks_r, V_r)
    sc2, adv2, lm2 = rlinf_scores(R2.numpy(), D2.numpy())
    cf2 = np.array([closed_form(k, V_r[i]) for i, k in enumerate(ks_r)])
    g = torch.as_tensor(cf2).reshape(-1, G)
    a_ref = ((g - g.mean(1, keepdim=True)) / (g.std(1, keepdim=True) + 1e-6)).reshape(-1)
    adv_first = adv2[0, :, 0].double()
    rand_ok = bool(np.abs(sc2.numpy() - cf2).max() < 1e-5)
    adv_ok = bool((adv_first - a_ref).abs().max() < 1e-4)
    # each valid decision gets the same advantage; steps after the first done are masked
    lm = lm2[:, :, 0]
    bcast_ok = bool(all(torch.allclose(adv2[:, b, 0][lm[:, b]], adv_first[b].float().expand(int(lm[:, b].sum())), atol=1e-6)
                        for b in range(nb)))
    # same-V early vs late success: earlier success strictly higher (V < 1)
    vv = np.full((2, T), 0.7, np.float32)
    R3, D3, _, _ = simulate([4, 12], vv)
    sc3, _, _ = rlinf_scores(R3.numpy(), D3.numpy(), group_size=2)
    early_ok = bool(sc3[0] > sc3[1])
    # adversarial (reported, not a pass criterion): late success with high V vs early success with low V. The score
    # gives late(k=14, V=0.9) > early(k=3, V=0.2): the bonus differs by at most lambda, success vs fail never flips.
    va_ = np.stack([np.full(T, 0.2), np.full(T, 0.9)]).astype(np.float32)
    Ra, Da, _, _ = simulate([3, 14], va_)
    sca, _, _ = rlinf_scores(Ra.numpy(), Da.numpy(), group_size=2)
    res["adversarial_early_lowV_vs_late_highV"] = dict(early_k3_v02=float(sca[0]), late_k14_v09=float(sca[1]))
    # flag off / eval split: reward is the sparse reward object unchanged
    R4, _, S4, _ = simulate(ks_r[:64], V_r[:64], split="eval", ignore_term=True)
    eval_ok = bool(torch.equal(R4, S4))
    # lambda = 0 -> bitwise sparse
    R5, _, S5, _ = simulate(ks_r[:64], V_r[:64], lam=0.0)
    lam0_ok = bool(torch.equal(R5, S5))
    # eval-split p logging: p = 1 after success (decisions k+1..16), V before
    _, _, _, s6 = simulate([5], V_r[:1], split="eval", ignore_term=True)
    p6 = s6._vs_row(0)["vs_p"]
    p6_ref = (float(V_r[0, :5].sum()) + 11) / T
    evlog_ok = abs(p6 - p6_ref) < 1e-5
    # zero-advantage groups under the score (continuous) vs sparse
    zs = float((torch.as_tensor(np.array([k > 0 for k in ks_r], float)).reshape(-1, G).std(1) == 0).float().mean())
    zv = float((g.std(1) == 0).float().mean())
    # Platt step of Potential("vla", t036) reproduces vhat_end_all from its raw column
    from vla_residual.gate import PRED_ROOT
    from vla_residual.potential import Potential, _logit
    pot = Potential("vla", root=PRED_ROOT["end"])
    va = np.load("/outputs/StochRL/t036/vhat_end_all.npz")
    raw = torch.as_tensor(va["vhat_end_raw"].reshape(-1)).double()
    cal = torch.sigmoid(pot.a * _logit(raw) + pot.b).float().numpy()
    platt_err = float(np.abs(cal - va["vhat_end"].reshape(-1)).max())
    res.update(order_ok=order_ok, archetype_match=match_ok, archetype_log_row_match=row_ok,
               bound_success_min=worst_succ, bound_fail_max=best_fail, random_match=rand_ok,
               random_max_abs_err=float(np.abs(sc2.numpy() - cf2).max()), grpo_adv_match=adv_ok,
               adv_broadcast_masked=bcast_ok, early_beats_late_same_v=early_ok, eval_reward_unchanged=eval_ok,
               lambda0_bitwise_sparse=lam0_ok, eval_p_logging=evlog_ok,
               zero_adv_frac_random=dict(sparse=zs, score=zv),
               platt_vs_vhat_end_all_max_abs=platt_err, platt_ok=platt_err < 1e-5)
    keys = ["order_ok", "archetype_match", "archetype_log_row_match", "random_match", "grpo_adv_match",
            "adv_broadcast_masked", "early_beats_late_same_v", "eval_reward_unchanged", "lambda0_bitwise_sparse",
            "eval_p_logging", "platt_ok"]
    res["all_pass"] = all(res[k] for k in keys)
    return res


# ------------------------------------------------------------------ env (GPU)
def make_env(split, vscore, seed, batch=32, lam=LAM):
    from vla_residual import core as V
    from vla_residual.validate import make_cfg

    extra = dict(vhat_score=bool(vscore), vhat_score_lambda=lam)
    if split == "eval":
        cfg = make_cfg("eval", n_eval=V.N_EVAL_DEFAULT, auto_reset=False, ignore_term=True, **extra)
    else:
        cfg = make_cfg("train", auto_reset=False, ignore_term=False, group_size=G, **extra)
    cfg.seed = seed
    return V.ResidualVLAEnv(cfg, batch, 0, 1, None)


def run_train(vscore, seed, n_roll, log_dir=None):
    from vla_residual import core as V
    from vla_residual.gate import PRED_ROOT
    from vla_residual.potential import Potential

    env = make_env("train", vscore, seed)
    env.log_dir = log_dir
    pot = Potential("vla", device=env.device, root=PRED_ROOT["end"])
    g = torch.Generator().manual_seed(seed + 17)
    std = math.exp(-1.5)
    out = dict(r=[], te=[], tr=[], v=[], obs=[], eids=[])
    for _ in range(n_roll):
        obs, _ = env.reset()
        out["eids"].append(env.eids.clone())
        rr, tt, uu, vv, oo = [], [], [], [], [obs["states"].cpu()]
        for d in range(V.T_DEC):
            vv.append(pot(feat_raw=env.feat_raw).cpu())  # independent V_hat_end of the decision-d state
            u = torch.randn(env.num_envs, 1, V.ACT_DIM, generator=g).to(env.device) * std
            o, r, te, tr, _ = env.chunk_step(u)
            rr.append(r[:, 0].cpu()); tt.append(te[:, 0].cpu()); uu.append(tr[:, 0].cpu()); oo.append(o[0]["states"].cpu())
        out["r"].append(torch.stack(rr)); out["te"].append(torch.stack(tt)); out["tr"].append(torch.stack(uu))
        out["v"].append(torch.stack(vv)); out["obs"].append(torch.stack(oo))
    cat = {k: torch.cat(v, dim=0 if k == "eids" else 1) for k, v in out.items()}
    return cat


def first_done(te, tr):
    d = (te | tr).numpy()
    return np.argmax(d, 0)  # 0-based index of the first done step


def mode_env(seed=3, n_roll=2):
    t0 = time.time()
    logd = OUT / "env_on_logs"
    logd.mkdir(parents=True, exist_ok=True)
    for f in logd.glob("*.jsonl"):
        f.unlink()
    A = run_train(False, seed, n_roll)
    Bn = run_train(True, seed, n_roll, log_dir=str(logd))
    C2 = run_train(False, seed, n_roll)
    res = dict(seed=seed, n_episodes=int(Bn["r"].shape[1]), wall_s=None)
    # (a) score
    sc, adv, lm = rlinf_scores(Bn["r"].numpy(), (Bn["te"] | Bn["tr"]).numpy())
    fd = first_done(Bn["te"], Bn["tr"])
    cf = []
    for b in range(Bn["r"].shape[1]):
        k = int(fd[b]) + 1 if bool(Bn["te"][fd[b], b]) else 0
        cf.append(closed_form(k, Bn["v"][:, b].numpy()))
    cf = np.array(cf)
    res["score_max_abs_err"] = float(np.abs(sc.numpy() - cf).max())
    res["score_match"] = res["score_max_abs_err"] < 1e-5
    rows = [json.loads(l) for l in open(logd / "train_episodes.jsonl")]
    # rows are logged in finishing order; match by (rollout, slot) through eid + score multiset per rollout
    res["log_rows"] = len(rows)
    res["log_vs_score_match"] = bool(np.allclose(np.sort([r["vs_score"] for r in rows]), np.sort(cf), atol=1e-5))
    # sparse part of on-run rewards: success decisions; bonus = reward - sparse
    sparse_B = (Bn["te"] & (torch.arange(T)[:, None] <= torch.as_tensor(fd)[None])).float()
    bonus = Bn["r"] - sparse_B
    exp_bonus = torch.zeros_like(bonus)
    for b in range(bonus.shape[1]):
        k = int(fd[b]) + 1 if bool(Bn["te"][fd[b], b]) else 0
        for t in range(int(fd[b]) + 1):
            exp_bonus[t, b] = LAM / T * (float(Bn["v"][t, b]) + ((T - k) if (k and t == k - 1) else 0.0))
    res["bonus_max_abs_err"] = float((bonus - exp_bonus).abs().max())
    res["bonus_ok"] = res["bonus_max_abs_err"] < 1e-6
    # (b) dynamics: on vs off agreement relative to off vs off
    def agree(X, Y):
        return dict(term=float((X["te"] == Y["te"]).float().mean()), trunc=float((X["tr"] == Y["tr"]).float().mean()),
                    obs_rows=float((X["obs"] == Y["obs"]).all(-1).float().mean()),
                    sparse_reward_equal_episodes=float((X["te"] == Y["te"]).all(0).float().mean()),
                    eids_equal=bool(torch.equal(X["eids"], Y["eids"])))
    res["agree_off_on"] = agree(A, Bn)
    res["agree_on_off2"] = agree(Bn, C2)
    res["agree_off_off2"] = agree(A, C2)
    res["off_reward_is_sparse"] = bool(set(torch.unique(A["r"]).tolist()) <= {0.0, 1.0})
    # (c) zero-advantage groups
    once_B = Bn["te"].any(0).float()
    res["train_success_on"] = float(once_B.mean())
    res["train_success_off"] = float(A["te"].any(0).float().mean())
    res["zero_adv_frac_sparse_on_run"] = float((once_B.reshape(-1, G).std(1) == 0).float().mean())
    res["zero_adv_frac_score_on_run"] = float((sc.reshape(-1, G).std(1) == 0).float().mean())
    fail = once_B == 0
    p_fail = torch.as_tensor(cf)[fail.numpy()] / LAM
    res["fail_mean_p"] = dict(n=int(fail.sum()), mean=float(p_fail.mean()) if len(p_fail) else None,
                              frac_gt_0p5=float((p_fail > 0.5).float().mean()) if len(p_fail) else None)
    res["score_quantiles"] = dict(success=np.percentile(cf[~fail.numpy()], [0, 50, 100]).tolist() if (~fail).any() else None,
                                  fail=np.percentile(cf[fail.numpy()], [0, 50, 100]).tolist() if fail.any() else None)
    res["wall_s"] = round(time.time() - t0, 1)
    res["all_pass"] = bool(res["score_match"] and res["log_vs_score_match"] and res["bonus_ok"] and res["off_reward_is_sparse"])
    return res


def mode_heldout(n=64, batch=32):
    import pandas as pd
    from vla_residual import core as V

    t0 = time.time()
    ref = pd.read_parquet("/outputs/StochRL/t036/val/b0_gates.parquet")
    ref = ref[ref.tag == "b0"] if "b0" in set(ref.tag) else ref
    refd = {(int(r.eid), int(r.dec)): float(r.v_end) for r in ref.itertuples()}
    env = make_env("eval", True, 1000, batch)
    rows = []
    for b in range(n // batch):
        env.reset(options={"env_idx": torch.arange(batch)}) if b else env.reset()
        for d in range(V.T_DEC):
            v = env.vs_pot(feat_raw=env.feat_raw).cpu()
            for i in range(batch):
                rows.append(dict(eid=int(env.eids[i]), dec=d, v=float(v[i])))
            env.chunk_step(torch.zeros(batch, 1, V.ACT_DIM, device=env.device))
    m = [(r["v"], refd[(r["eid"], r["dec"])]) for r in rows if (r["eid"], r["dec"]) in refd]
    a = np.array(m)
    diff = np.abs(a[:, 0] - a[:, 1])
    # decision 0 states do not depend on PhysX history -> must match up to float noise
    m0 = np.array([abs(r["v"] - refd[(r["eid"], 0)]) for r in rows if r["dec"] == 0 and (r["eid"], 0) in refd])
    res = dict(n_matched=len(a), n_rows=len(rows), frac_abs_lt_1e4=float((diff < 1e-4).mean()),
               frac_abs_lt_1e2=float((diff < 1e-2).mean()), median_abs=float(np.median(diff)),
               max_abs=float(diff.max()), dec0_max_abs=float(m0.max()) if len(m0) else None,
               corr=float(np.corrcoef(a[:, 0], a[:, 1])[0, 1]), wall_s=round(time.time() - t0, 1))
    res["pass"] = bool(res["dec0_max_abs"] is not None and res["dec0_max_abs"] < 1e-3 and res["frac_abs_lt_1e2"] > 0.9)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["unit", "env", "heldout"], required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(unit=mode_unit, env=mode_env, heldout=mode_heldout)[a.mode]()
    (OUT / f"{a.mode}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
