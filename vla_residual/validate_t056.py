"""T056 validation (CPU): AR(1) exploration noise in the RLinf MLP (vla_residual.rlinf_ext, actor.model.vr_ou.rho).

The actor is built as RLinf builds it (get_model + rlinf_ext patches, t022_grpo actor.model), with a random (non-zero)
actor mean and per-dimension log std so that mean and std terms are exercised.
  V1 closed form   : rollout prev_logprobs == sum-free per-dim log N(u; mu + sigma rho eps_prev valid,
                     sigma^2 (1 - rho^2 valid)) computed in float64 by hand (valid = 0 rows: N(mu, sigma^2)), and
                     eps_t returned to the env == (u - mu) / sigma; rho in {0.5, 0.8}.
  V2 ratio = 1     : the update-time forward (default_forward on the stored forward_inputs incl. ou_prev) reproduces
                     prev_logprobs (PPO/GRPO ratio exactly 1 before the first step) and its gradient reaches
                     actor_mean and actor_logstd.
  V3 rho = 0 == E2 : with the same weights and RNG state, rho = 0 gives bitwise the same u, prev_logprobs, update-time
                     logprobs and entropy as the stock MLPPolicy (vr_ou.rho = null), for valid 0 and 1 rows.
  V4 process       : feeding eps_t back as ou_prev for 16 decisions x 20000 chains (mu = 0): per-decision marginal std
                     of eps ~ 1 and lag-1 autocorrelation ~ rho; the same draws through t056_stage1.ar1_noise agree.
  V5 guards        : rho >= 1 and missing ou_prev raise.
usage: PYTHONPATH=third_party/RLinf:. python -m vla_residual.validate_t056 [--out /outputs/StochRL/t056/val/cpu.json]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from omegaconf import OmegaConf

from vla_residual import rlinf_ext

CFG = Path(__file__).parent / "configs" / "t022_grpo.yaml"
A = 7


def build(rho, seed=0, logstd=(-1.5, -1.7, -2.0, -1.2, -1.5, -2.5, -1.0)):
    import rlinf.models.embodiment.mlp_policy as mp

    rlinf_ext.register()
    mcfg = OmegaConf.load(CFG).actor.model
    mcfg = OmegaConf.merge(mcfg, OmegaConf.create({"vr_init": {"init_logstd": list(logstd)}, "vr_ou": {"rho": rho}}))
    torch.manual_seed(seed)
    m = mp.get_model(mcfg, torch.float32)
    g = torch.Generator().manual_seed(100 + seed)
    with torch.no_grad():
        m.actor_mean.weight.copy_(0.05 * torch.randn(m.actor_mean.weight.shape, generator=g))
        m.actor_mean.bias.copy_(0.3 * torch.randn(m.actor_mean.bias.shape, generator=g))
    return m.float()


def obs(B, seed, valid_frac=0.5):
    g = torch.Generator().manual_seed(seed)
    st = torch.randn(B, 2092, generator=g)
    eps = torch.randn(B, A, generator=g)
    valid = (torch.rand(B, 1, generator=g) < valid_frac).float()
    return {"states": st, "ou_prev": torch.cat([eps * valid, valid], 1)}


def closed_form(m, o, u, rho):
    with torch.no_grad():
        mu = m.actor_mean(m.backbone(o["states"])).double()
    sig = torch.exp(m.actor_logstd.detach().double())
    eps, v = o["ou_prev"][:, :A].double(), o["ou_prev"][:, A:].double()
    loc = mu + sig * rho * v * eps
    var = sig ** 2 * (1 - rho * rho * v)
    lp = -0.5 * (u.double() - loc) ** 2 / var - 0.5 * torch.log(2 * math.pi * var)
    return lp, mu, sig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = {}
    B = 512
    # V1 + V2
    for rho in (0.5, 0.8):
        m = build(rho)
        o = obs(B, 1)
        torch.manual_seed(7)
        chunk, r = m.predict_action_batch(o, mode="train")
        u, eps = chunk[:, 0, :A], chunk[:, 0, A:]
        lp_ref, mu, sig = closed_form(m, o, u, rho)
        e1 = float((r["prev_logprobs"].double() - lp_ref).abs().max())
        e2 = float((eps.double() - (u.double() - mu) / sig).abs().max())
        m.train()
        out = m.default_forward(r["forward_inputs"], compute_values=False)
        e3 = float((out["logprobs"] - r["prev_logprobs"]).abs().max())
        out["logprobs"].sum().backward()
        gm = float(m.actor_mean.weight.grad.abs().sum())
        gl = float(m.actor_logstd.grad.abs().sum())
        res[f"rho{rho}"] = dict(V1_logp_maxabs_vs_closed_form=e1, V1_eps_maxabs=e2, V2_ratio_logp_maxabs=e3,
                                V2_grad_mean=gm, V2_grad_logstd=gl,
                                V1_pass=e1 < 1e-4 and e2 < 1e-5, V2_pass=e3 == 0.0 and gm > 0 and gl > 0)
    # V3 rho = 0 bitwise vs the stock path
    v3 = {}
    for seed in (0, 1, 2):
        m0, ms = build(0.0, seed), build(None, seed)
        assert all(torch.equal(x, y) for x, y in zip(m0.state_dict().values(), ms.state_dict().values()))
        o = obs(B, 10 + seed)
        torch.manual_seed(seed)
        c0, r0 = m0.predict_action_batch(o, mode="train")
        torch.manual_seed(seed)
        cs, rs = ms.predict_action_batch({"states": o["states"]}, mode="train")
        same_u = torch.equal(c0[:, :, :A], cs)
        same_lp = torch.equal(r0["prev_logprobs"], rs["prev_logprobs"])
        f0 = m0.default_forward(r0["forward_inputs"], compute_values=False)
        fs = ms.default_forward(rs["forward_inputs"], compute_values=False)
        same_f = torch.equal(f0["logprobs"], fs["logprobs"]) and torch.equal(f0["entropy"], fs["entropy"])
        ce, _ = m0.predict_action_batch(o, mode="eval")
        cse, _ = ms.predict_action_batch({"states": o["states"]}, mode="eval")
        same_eval = torch.equal(ce[:, :, :A], cse)
        v3[f"seed{seed}"] = dict(u=same_u, prev_logprobs=same_lp, update_logprobs_entropy=same_f, eval_action=same_eval)
    res["V3_rho0_bitwise_vs_stock"] = v3
    res["V3_pass"] = all(all(d.values()) for d in v3.values())
    # V4 process statistics via the policy itself (mu = 0, sigma fixed)
    from vla_residual.t056_stage1 import ar1_noise

    for rho in (0.5, 0.8):
        m = build(rho, logstd=(-1.5,) * 7)
        with torch.no_grad():
            m.actor_mean.weight.zero_(); m.actor_mean.bias.zero_()
        N = 20000
        st = torch.zeros(N, 2092)
        prev = torch.zeros(N, A + 1)
        E = []
        torch.manual_seed(3)
        for t in range(16):
            ch, _ = m.predict_action_batch({"states": st, "ou_prev": prev}, mode="train")
            e = ch[:, 0, A:]
            E.append(e)
            prev = torch.cat([e, torch.ones(N, 1)], 1)
        E = torch.stack(E, 1)  # N, T, A
        sd = E.std(dim=(0, 2))
        ac = torch.stack([(E[:, t] * E[:, t - 1]).mean() / (E[:, t].std() * E[:, t - 1].std()) for t in range(1, 16)])
        xi = torch.randn(N, 16, A, generator=torch.Generator().manual_seed(4))
        E2 = ar1_noise(xi, rho)
        ac2 = float(torch.stack([(E2[:, t] * E2[:, t - 1]).mean() for t in range(1, 16)]).mean())
        res[f"V4_rho{rho}"] = dict(sd_min=float(sd.min()), sd_max=float(sd.max()), lag1_mean=float(ac.mean()),
                                   stage1_sd=float(E2.std()), stage1_lag1=ac2,
                                   pass_=bool((sd - 1).abs().max() < 0.02 and abs(float(ac.mean()) - rho) < 0.01
                                              and abs(float(E2.std()) - 1) < 0.01 and abs(ac2 - rho) < 0.01))
    # V5 guards
    g = {}
    try:
        build(1.0)
        g["rho1_raises"] = False
    except AssertionError:
        g["rho1_raises"] = True
    try:
        build(0.5).predict_action_batch({"states": torch.zeros(2, 2092)})
        g["missing_ou_prev_raises"] = False
    except AssertionError:
        g["missing_ou_prev_raises"] = True
    res["V5"] = g
    res["PASS"] = (all(res[f"rho{r}"]["V1_pass"] and res[f"rho{r}"]["V2_pass"] for r in (0.5, 0.8)) and res["V3_pass"]
                   and all(res[f"V4_rho{r}"]["pass_"] for r in (0.5, 0.8)) and all(g.values()))
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
