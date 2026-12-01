"""T054 pre-training checks: GRPO mix-hold score (results -> /outputs/StochRL/t054/val/).

Score (pre-registered, train split, success never terminates, truncation at decision 16):
  mix      R = 0.5 1[once] + 0.5 1[end] + 0.5 (1/16) sum_t h_t          (h_t = success after decision t, end = h_16)
  mix_cost R = mix - beta (1/16) sum_t ||tanh u_t||^2

--mode unit (CPU): ResidualVLAEnv._mix_update / _mix_score driven by synthetic success sequences (incl. regain / loss)
    -> RLinf calculate_scores == closed form exactly (mix), to float tolerance (mix_cost); all-equal group -> advantage
    exactly 0; rewards zero except the truncation step; residual pre/post bookkeeping by hand.
--mode beta (CPU): beta such that the init policy's (mean u = 0 by zero_last, std exp(-1.5), state independent) cost
    term E[beta (1/16) sum_t ||tanh u_t||^2] = 0.05. Monte Carlo 4e7 draws per dim.
--mode env (GPU, one process; real train-split env, 32 envs, group 8, 2 rollouts, same seed + same u every run):
    O1 E2 code (origin/exp/dist-progress core.py, shared scene / pi0.5) -> N1 new default -> M mix -> K mix_cost
    -> N2 new default -> O2 E2 code.  Default bitwise: N vs O rewards / term / trunc exactly equal, obs row agreement
    N-O vs O1-O2 (run-to-run PhysX / pi0.5 floor). Mix: no term, trunc only at decision 16, reward zero except
    decision 16, RLinf score == closed form from the env's own per-decision success flags and fed u, train_episodes
    score == closed form. Auto-reset: an auto_reset=True mix env runs 2 x 16 decisions: dones only at decisions
    16 / 32, every slot gets a new episode (eid redrawn, dec back to 0, final_info present).
    Cost term on these init-noise rollouts (beta check on real rollouts).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from vla_residual.validate_t048 import rlinf_scores

OUT = Path("/outputs/StochRL/t054/val")
G, T = 8, 16
STD0 = math.exp(-1.5)  # t022 init_logstd
COST_TARGET = 0.05


def closed_form(once, h, s2=None, beta=0.0):
    """once [B] bool, h [T, B] bool (success after each decision), s2 [T, B] ||tanh u||^2."""
    r = 0.5 * once.astype(np.float64) + 0.5 * h[-1].astype(np.float64) + 0.5 * h.mean(0)
    if beta:
        r = r - beta * s2.mean(0)
    return r


# ------------------------------------------------------------------ unit (CPU)
def stub(B, mix=True, beta=0.0):
    from vla_residual.core import ResidualVLAEnv

    keys = ("hsum", "csum", "nlost", "n_pre", "n_post", "z_pre", "z_post", "zabs_pre", "zabs_post", "sn_pre",
            "sn_post", "s2_pre", "s2_post", "n_hold", "z_hold", "sn_hold")
    s = SimpleNamespace(mix=mix, mix_beta=beta, max_dec=T, res_log=True, alpha=torch.tensor([0.02] * 3 + [0.1] * 3 + [2.0]),
                        mx={k: torch.zeros(B) for k in keys}, mx_hprev=torch.zeros(B, dtype=torch.bool),
                        mx_ended=torch.zeros(B, dtype=torch.bool), mx_end=torch.zeros(B, dtype=torch.bool),
                        success_once=torch.zeros(B, dtype=torch.bool), dec=torch.zeros(B, dtype=torch.long))
    for f in ("_mix_update", "_mix_score", "_mx_row"):
        setattr(s, f, getattr(ResidualVLAEnv, f).__get__(s))
    return s


def simulate(any_seq, end_seq, U, beta=0.0):
    """Mimics chunk_step's order with auto_reset False: dec += 1, newly, once_before, success_once |= any, term = 0,
    trunc = dec >= T, _mix_update. any_seq / end_seq [T, B] bool, U [T, B, 7]."""
    B = any_seq.shape[1]
    s = stub(B, True, beta)
    R, D = [], []
    for t in range(T):
        s.dec += 1
        s._once_before = s.success_once.clone()
        s.success_once |= any_seq[t]
        term = torch.zeros(B, dtype=torch.bool)
        trunc = (s.dec >= T) & ~term
        dones = term | trunc
        reward = (any_seq[t] & ~s._once_before).float()
        r = s._mix_update(reward, torch.tanh(U[t]), end_seq[t], trunc, dones)
        R.append(r); D.append(dones)
    return torch.stack(R), torch.stack(D), s


def mode_unit():
    g = torch.Generator().manual_seed(0)
    B = 8 * 64
    res = {}
    # success sequences: end-of-decision flag h_t random walk with regain / loss; once = any sim step (superset of h)
    start = torch.randint(1, T + 8, (B,), generator=g)  # > T -> never
    lose = torch.rand(B, generator=g) < 0.4
    h = torch.zeros(T, B, dtype=torch.bool)
    for b in range(B):
        k = int(start[b])
        for t in range(T):
            if t + 1 >= k:
                h[t, b] = not (lose[b] and (t % 3 == 2))
    touch = torch.rand(T, B, generator=g) < 0.03  # success only between decision boundaries (once without h)
    any_seq = h | touch
    # identical group (all 8 slots same sequence) to test exact zero advantage
    any_seq[:, :8] = any_seq[:, :1]; h[:, :8] = h[:, :1]
    U = torch.randn(T, B, 7, generator=g) * STD0
    once = any_seq.any(0).numpy()
    for beta in (0.0, 0.16):
        R, D, s = simulate(any_seq, h, U, beta)
        s2 = (torch.tanh(U) ** 2).sum(-1).numpy()
        cf = closed_form(once, h.numpy(), s2, beta)
        scores, adv, _ = rlinf_scores(R.numpy(), D.numpy())
        sc = scores.numpy().astype(np.float64)
        key = "mix" if beta == 0 else "mix_cost"
        res[key] = dict(max_abs_err=float(np.abs(sc - cf).max()),
                        exact=bool(np.array_equal(sc, cf.astype(np.float32).astype(np.float64))),
                        nonzero_reward_outside_T=int((R[:-1] != 0).sum()), dones_before_T=int(D[:-1].sum()),
                        score_vs_env=float(np.abs(s._mix_score().numpy() - cf).max()),
                        group0_adv_absmax=float(adv[:, :8].abs().max()) if beta == 0 else None)
        # pre / post bookkeeping by hand (pre: no success before the decision)
        ob = np.concatenate([np.zeros((1, B), bool), np.cumsum(any_seq.numpy(), 0)[:-1] > 0], 0)
        z = 1000 * 0.02 * np.tanh(U[..., 2].numpy())
        res[key]["n_post_ok"] = bool(np.array_equal(s.mx["n_post"].numpy(), ob.sum(0).astype(np.float32)))
        res[key]["z_post_err"] = float(np.abs(s.mx["z_post"].numpy() - (z * ob).sum(0)).max())
        res[key]["z_pre_err"] = float(np.abs(s.mx["z_pre"].numpy() - (z * ~ob).sum(0)).max())
        hp = np.concatenate([np.zeros((1, B), bool), h.numpy()[:-1]], 0)
        res[key]["n_hold_ok"] = bool(np.array_equal(s.mx["n_hold"].numpy(), hp.sum(0).astype(np.float32)))
        res[key]["nlost_ok"] = bool(np.array_equal(s.mx["nlost"].numpy(), (hp & ~h.numpy()).sum(0).astype(np.float32)))
    res["n_regain_episodes"] = int(((h[1:] & ~h[:-1]).sum(0) > 1).sum())
    ok = (res["mix"]["exact"] and res["mix"]["group0_adv_absmax"] == 0.0 and res["mix_cost"]["max_abs_err"] < 1e-5
          and all(res[k]["nonzero_reward_outside_T"] == 0 and res[k]["dones_before_T"] == 0 and res[k]["n_post_ok"]
                  and res[k]["n_hold_ok"] and res[k]["nlost_ok"] and res[k]["z_post_err"] < 1e-3
                  and res[k]["z_pre_err"] < 1e-3 and res[k]["score_vs_env"] < 1e-5 for k in ("mix", "mix_cost")))
    res["PASS"] = bool(ok)
    return res


def mode_beta():
    g = torch.Generator().manual_seed(1)
    vals = []
    for _ in range(40):
        e = torch.randn(1_000_000, 7, generator=g, dtype=torch.float64) * STD0
        vals.append(float((torch.tanh(e) ** 2).sum(1).mean()))
    c = float(np.mean(vals))
    se = float(np.std(vals) / math.sqrt(len(vals)))
    beta = COST_TARGET / c
    # per-episode spread of the cost term at init (16 decisions)
    e = torch.randn(200_000, T, 7, generator=g, dtype=torch.float64) * STD0
    ep = (torch.tanh(e) ** 2).sum(-1).mean(1)
    return dict(std0=STD0, E_sum7_tanh2=c, se=se, beta=beta, beta_rounded=round(beta, 4), target=COST_TARGET,
                cost_term_episode_sd=float(beta * ep.std()),
                note="init actor: zero_last -> mean u = 0 for every state; u = N(0, exp(-1.5)^2) per dim; "
                     "cost term independent of the state at init, so the rollout mean equals this expectation")


# ------------------------------------------------------------------ env (GPU)
def load_e2_core():
    src = subprocess.run(["git", "show", "origin/exp/dist-progress:vla_residual/core.py"], capture_output=True,
                         text=True, check=True).stdout
    tmp = Path(os.environ.get("T054_TMP", "/tmp")) / "core_e2.py"
    tmp.write_text(src)
    from vla_residual import core as V

    spec = importlib.util.spec_from_file_location("vla_residual.core_e2", tmp)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m._INNER = V._INNER          # share the one scene and pi0.5 (memory)
    m._VLA = V.get_vla()
    return m


def run_train(mod, extra, seed, n_roll, log_dir=None, auto_reset=False):
    from vla_residual.validate import make_cfg

    cfg = make_cfg("train", auto_reset=auto_reset, ignore_term=False, group_size=G, **extra)
    cfg.seed = seed
    env = mod.ResidualVLAEnv(cfg, 32, 0, 1, None)
    env.log_dir = log_dir
    gen = torch.Generator().manual_seed(seed + 17)
    out = dict(r=[], te=[], tr=[], obs=[], eids=[], h=[], once=[], u=[], dec=[], fin=[])
    n_dec = T * (2 if auto_reset else 1)
    for ro in range(n_roll if not auto_reset else 1):
        obs, _ = env.reset()
        out["eids"].append(env.eids.clone())
        rr, tt, uu, oo, hh, on, us, dd, ff = [], [], [], [obs["states"].cpu()], [], [], [], [], []
        for d in range(n_dec):
            u = torch.randn(env.num_envs, 1, mod.ACT_DIM, generator=gen).to(env.device) * STD0
            o, r, te, tr, inf = env.chunk_step(u)
            rr.append(r[:, 0].cpu()); tt.append(te[:, 0].cpu()); uu.append(tr[:, 0].cpu()); oo.append(o[0]["states"].cpu())
            ep = inf[0].get("final_info", inf[0])["episode"]
            hh.append(inf[0].get("final_info", inf[0])["success"].cpu()); on.append(ep["success_once"].cpu())
            us.append(u[:, 0].cpu()); dd.append(env.dec.cpu().clone())
            ff.append(("final_info" in inf[0], env.eids.clone()))
        for k, v in (("r", rr), ("te", tt), ("tr", uu), ("obs", oo), ("h", hh), ("once", on), ("u", us), ("dec", dd)):
            out[k].append(torch.stack(v))
        out["fin"].append(ff)
    mx_end = env.mx_end.cpu().clone() if getattr(env, "res_log", False) else None
    del env
    torch.cuda.empty_cache()
    res = {k: torch.cat(out[k], dim=0 if k == "eids" else 1) for k in ("r", "te", "tr", "obs", "eids", "h", "once", "u", "dec")}
    res["fin"] = out["fin"]
    res["mx_end"] = mx_end
    return res


def agree(X, Y):
    return dict(r_equal=bool(torch.equal(X["r"], Y["r"])), term_equal=bool(torch.equal(X["te"], Y["te"])),
                trunc_equal=bool(torch.equal(X["tr"], Y["tr"])),
                obs_rows=float((X["obs"] == Y["obs"]).all(-1).float().mean()),
                eids_equal=bool(torch.equal(X["eids"], Y["eids"])))


def check_mix(Mx, beta, logf=None):
    r, te, tr = Mx["r"].numpy(), Mx["te"].numpy(), Mx["tr"].numpy()
    h = Mx["h"].numpy().astype(bool)
    once = Mx["once"][-1].numpy().astype(bool)
    s2 = (torch.tanh(Mx["u"]) ** 2).sum(-1).numpy()
    cf = closed_form(once, h, s2, beta)
    scores, adv, _ = rlinf_scores(r, te | tr)
    sc = scores.numpy().astype(np.float64)
    d = dict(term_any=int(te.sum()), trunc_rows=[int(x) for x in np.nonzero(tr.any(1))[0]],
             trunc_all_at_T=bool(tr[-1].all() and not tr[:-1].any()),
             nonzero_reward_before_T=int((r[:-1] != 0).sum()),
             score_max_abs_err=float(np.abs(sc - cf).max()),
             score_exact=bool(np.array_equal(sc, cf.astype(np.float32).astype(np.float64))) if not beta else None,
             once_mean=float(once.mean()), end_mean=float(h[-1].mean()), hold_frac_mean=float(h.mean()),
             once_not_end=int((once & ~h[-1]).sum()), lost_events=int((h[:-1] & ~h[1:]).sum()),
             regain_events=int((~h[:-1] & h[1:]).sum()),
             cost_term_mean=float((0.0 if not beta else beta) * s2.mean()),
             cost_raw_mean=float(s2.mean()), score_mean=float(cf.mean()))
    grp = cf.reshape(-1, G) if cf.shape[0] % G == 0 else None
    eids = Mx["eids"].numpy().reshape(-1, G)
    d["groups_same_eid"] = bool((eids == eids[:, :1]).all())
    if grp is not None:
        d["all_equal_score_groups"] = float(np.mean([len(set(g.tolist())) == 1 for g in grp]))
        d["all_equal_once_groups"] = float(np.mean([len(set(g.tolist())) == 1 for g in once.reshape(-1, G)]))
    if logf and Path(logf).exists():
        rows = [json.loads(l) for l in open(logf)]
        ls = np.array([r_["score"] for r_ in rows], float)
        d["log_rows"] = len(rows)
        d["log_score_max_abs_err"] = float(np.abs(np.sort(ls) - np.sort(cf)).max()) if len(ls) == len(cf) else None
        d["log_dec_all_T"] = bool(all(r_["dec"] == T for r_ in rows))
    return d


def mode_env(seed=3, n_roll=2, beta=None):
    from vla_residual import core as V

    t0 = time.time()
    if beta is None:
        beta = json.loads((OUT / "beta.json").read_text())["beta_rounded"]
    res = dict(seed=seed, beta=beta)
    logd = OUT / "env_logs"
    for sub in ("mix", "mix_cost"):
        (logd / sub).mkdir(parents=True, exist_ok=True)
        for f in (logd / sub).glob("*.jsonl"):
            f.unlink()
    E2 = load_e2_core()
    O1 = run_train(E2, {}, seed, n_roll)
    N1 = run_train(V, {}, seed, n_roll)
    M = run_train(V, dict(score_mode="mix"), seed, n_roll, log_dir=str(logd / "mix"))
    K = run_train(V, dict(score_mode="mix_cost", mix_beta=beta), seed, n_roll, log_dir=str(logd / "mix_cost"))
    N2 = run_train(V, {}, seed, n_roll)
    O2 = run_train(E2, {}, seed, n_roll)
    res["default"] = dict(O1_N1=agree(O1, N1), N2_O2=agree(N2, O2), O1_O2=agree(O1, O2), N1_N2=agree(N1, N2),
                          N1_reward_is_sparse_first_success=bool(((N1["r"] == 0) | (N1["r"] == 1)).all()))
    res["mix"] = check_mix(M, 0.0, logd / "mix" / "train_episodes.jsonl")
    res["mix_cost"] = check_mix(K, beta, logd / "mix_cost" / "train_episodes.jsonl")
    # auto-reset: 32 decisions with auto_reset=True
    A = run_train(V, dict(score_mode="mix"), seed + 1, 1, auto_reset=True)
    dn = (A["te"] | A["tr"]).numpy()
    fin_rows = [i for i, (has, _) in enumerate(A["fin"][0]) if has]
    e_first = A["fin"][0][T - 2][1]
    e_after = A["fin"][0][T - 1][1]
    res["auto_reset"] = dict(done_rows=[int(x) for x in np.nonzero(dn.any(1))[0]],
                             all_slots_done_at_16_32=bool(dn[T - 1].all() and dn[2 * T - 1].all()
                                                          and dn.sum() == 2 * dn.shape[1]),
                             final_info_rows=fin_rows,
                             eids_redrawn=float((e_first != e_after).float().mean()),
                             dec_after_reset=sorted(set(A["dec"][T - 1].tolist())),
                             dec_at_17=sorted(set(A["dec"][T].tolist())),
                             second_episode_rewards_only_at_32=bool((A["r"][T:2 * T - 1] == 0).all()))
    d, m, k, a = res["default"], res["mix"], res["mix_cost"], res["auto_reset"]
    floor_ok = d["O1_N1"]["obs_rows"] >= min(d["O1_O2"]["obs_rows"], d["N1_N2"]["obs_rows"]) - 0.03
    res["PASS"] = dict(
        default=bool(d["O1_N1"]["eids_equal"] and d["N2_O2"]["eids_equal"] and floor_ok
                     and d["N1_reward_is_sparse_first_success"]),
        default_note="exact r/term/trunc equality N vs O expected up to the PhysX floor (see *_equal flags)",
        mix=bool(m["term_any"] == 0 and m["trunc_all_at_T"] and m["nonzero_reward_before_T"] == 0 and m["score_exact"]
                 and m.get("log_score_max_abs_err", 1) < 1e-6 and m.get("log_dec_all_T")),
        mix_cost=bool(k["term_any"] == 0 and k["trunc_all_at_T"] and k["nonzero_reward_before_T"] == 0
                      and k["score_max_abs_err"] < 1e-5 and k.get("log_score_max_abs_err", 1) < 1e-5),
        auto_reset=bool(a["all_slots_done_at_16_32"] and a["eids_redrawn"] > 0.9 and a["dec_after_reset"] == [0]
                        and a["second_episode_rewards_only_at_32"]))
    res["wall_s"] = round(time.time() - t0, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["unit", "beta", "env"], required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(unit=mode_unit, beta=mode_beta, env=mode_env)[a.mode]()
    (OUT / f"{a.mode}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
