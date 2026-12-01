"""RLinf extension for T022 (loaded in every Ray worker via RLINF_EXT_MODULE=vla_residual.rlinf_ext).

No RLinf source edits beyond T021's patch 0001. Everything below is opt-in through config keys that only our
configs set, so stock configs behave exactly as before:
  env.{train,eval}.vla_residual          -> env class = vla_residual.core.ResidualVLAEnv
  actor.model.vr_init                    -> MLP init: actor mean last layer zero (vr_zero_last), initial log-std
                                            (vr_init_logstd; PPO/GRPO state-free param, SAC/CrossQ via the log-std
                                            layer bias with zero weights)
  (obs key "expert_u" is added to RLinf's env->rollout observation whitelist)
  rollout.expert_model.vr_expert_obs_key -> "expert" MLP returns env_obs[key] as its action (scripted privileged
                                            expert computed in the env; DAgger labels). Student never sees the key.
  actor.model.vr_ou.rho (float)          -> T056 AR(1) exploration noise eps_t = rho eps_{t-1} + sqrt(1-rho^2) xi_t,
                                            u_t = mu(o_t) + sigma eps_t. eps_{t-1} comes from the env obs key "ou_prev"
                                            (env.*.vla_residual.ou_obs=True) and is stored in forward_inputs, so the
                                            policy pi(u_t | o_t, eps_{t-1}) = N(mu + sigma rho eps_{t-1}, sigma^2 (1-rho^2))
                                            (first decision: N(mu, sigma^2)) has an exact log-prob in the update.
  algorithm.vr_anchor (float)            -> SAC/CrossQ actor loss += vr_anchor * mean ||tanh(mu)||^2 (T011 lesson)
"""
from __future__ import annotations

import math


def _patch_env_cls():
    import rlinf.envs as envs

    orig = envs.get_env_cls
    if getattr(orig, "_vr", False):
        return

    def get_env_cls(env_type, env_cfg=None):
        if env_cfg is not None and env_cfg.get("vla_residual", None) is not None:
            from vla_residual.core import ResidualVLAEnv

            return ResidualVLAEnv
        return orig(env_type, env_cfg)

    get_env_cls._vr = True
    envs.get_env_cls = get_env_cls
    try:
        import rlinf.workers.env.env_worker as ew

        ew.get_env_cls = get_env_cls
    except Exception:  # pragma: no cover - only workers that host envs need it
        pass


def _log_logstd(model):
    """T046 (logging only, opt-in via VR_LOG_LOGSTD=1): append the rollout policy's state-free log std to
    $VR_LOG_DIR/logstd.jsonl whenever it changes (= once per weight sync, i.e. per update)."""
    import os

    if os.environ.get("VR_LOG_LOGSTD") != "1" or not getattr(model, "independent_std", False):
        return
    import json
    import time

    v = [round(float(x), 6) for x in model.actor_logstd.detach().float().reshape(-1).cpu()]
    if v == getattr(model, "_vr_last_logstd", None):
        return
    model._vr_last_logstd = v
    n = getattr(model, "_vr_logstd_n", 0)
    model._vr_logstd_n = n + 1
    with open(os.path.join(os.environ.get("VR_LOG_DIR", "."), "logstd.jsonl"), "a") as f:
        f.write(json.dumps(dict(version=n, time=time.time(), logstd=v)) + "\n")


def ou_dist(mean, logstd, prev, rho):
    """T056: conditional Gaussian of u_t given eps_{t-1}. prev = [eps_{t-1} (A) | valid (1)] (valid 0 at episode start).
    Returns (loc, scale). rho = 0 gives exactly (mean, exp(logstd)) (bitwise: + std * 0, * 1)."""
    import torch

    std = torch.exp(logstd)
    prev = prev.to(mean.device, mean.dtype)
    valid = prev[:, -1:]
    eps = prev[:, :-1]
    loc = mean + std * (rho * valid * eps)
    s = torch.where(valid > 0, torch.full_like(valid, math.sqrt(1.0 - rho * rho)), torch.ones_like(valid))
    return loc, std * s


def _patch_mlp():
    import torch
    import rlinf.models.embodiment.mlp_policy as mp
    from rlinf.models.embodiment.mlp_policy.mlp_policy import MLPPolicy

    if getattr(mp.get_model, "_vr", False):
        return
    orig_get = mp.get_model

    def get_model(cfg, torch_dtype=torch.bfloat16):
        model = orig_get(cfg, torch_dtype)
        vi = cfg.get("vr_init", None)
        if vi is not None and isinstance(model, MLPPolicy):
            with torch.no_grad():
                if vi.get("zero_last", False):
                    model.actor_mean.weight.zero_()
                    model.actor_mean.bias.zero_()
                ls = vi.get("init_logstd", None)
                if ls is not None and not isinstance(ls, (int, float)):  # T046: per-dimension list
                    vec = torch.tensor([float(x) for x in ls], dtype=model.actor_logstd.dtype)
                    assert model.independent_std, "per-dimension init_logstd needs independent_std"
                    assert vec.numel() == model.actor_logstd.numel(), (
                        f"init_logstd has {vec.numel()} values, expected {model.actor_logstd.numel()}")
                    model.actor_logstd.copy_(vec.reshape(model.actor_logstd.shape))
                elif ls is not None:
                    if model.independent_std:
                        model.actor_logstd.fill_(float(ls))
                    else:  # logstd = lo + 0.5 (hi - lo) (tanh(x) + 1)
                        lo, hi = model.logstd_range
                        y = 2 * (float(ls) - lo) / (hi - lo) - 1
                        model.actor_logstd.weight.zero_()
                        model.actor_logstd.bias.fill_(math.atanh(max(-0.999, min(0.999, y))))
        ou = cfg.get("vr_ou", None)
        if ou is not None and ou.get("rho", None) is not None and isinstance(model, MLPPolicy):
            rho = float(ou.rho)
            assert 0.0 <= rho < 1.0, f"vr_ou.rho must be in [0, 1), got {rho}"
            assert model.independent_std and model.action_scale is None and model.num_action_chunks == 1, (
                "vr_ou needs the PPO/GRPO MLP (independent std, no tanh, 1 chunk)")
            model.vr_ou_rho = rho
        key = cfg.get("vr_expert_obs_key", None)
        if key is not None and model is not None:
            model.vr_expert_obs_key = str(key)
        return model

    get_model._vr = True
    mp.get_model = get_model

    orig_pred = MLPPolicy.predict_action_batch

    def predict_action_batch(self, env_obs, *args, **kwargs):
        if getattr(self, "vr_ou_rho", None) is not None:
            _log_logstd(self)
            return _ou_predict(self, env_obs, *args, **kwargs)
        chunk_actions, result = orig_pred(self, env_obs, *args, **kwargs)
        _log_logstd(self)
        key = getattr(self, "vr_expert_obs_key", None)
        if key is not None:
            a = env_obs[key].to(chunk_actions.device, chunk_actions.dtype)
            a = a.reshape(chunk_actions.shape[0], -1)
            result["forward_inputs"]["action"] = a.clone()
            result["forward_inputs"]["model_action"] = a.clone()
            chunk_actions = a.reshape(chunk_actions.shape)
        return chunk_actions, result

    MLPPolicy.predict_action_batch = predict_action_batch

    orig_default = MLPPolicy.default_forward

    def default_forward(self, forward_inputs, compute_logprobs=True, compute_entropy=True, compute_values=True,
                        **kwargs):
        rho = getattr(self, "vr_ou_rho", None)
        if rho is None:
            return orig_default(self, forward_inputs, compute_logprobs=compute_logprobs,
                                compute_entropy=compute_entropy, compute_values=compute_values, **kwargs)
        from torch.distributions.normal import Normal

        assert "ou_prev" in forward_inputs, "vr_ou.rho set but forward_inputs has no ou_prev (env ou_obs off?)"
        states = forward_inputs["states"]
        feat = self.backbone(states)
        mean = self.actor_mean(feat)
        loc, scale = ou_dist(mean, self.actor_logstd.expand_as(mean), forward_inputs["ou_prev"], rho)
        probs = Normal(loc, scale)
        out = {}
        if compute_logprobs:
            out["logprobs"] = probs.log_prob(forward_inputs["action"])
        if compute_entropy:
            out["entropy"] = probs.entropy()
        if compute_values:
            if getattr(self, "value_head", None):
                out["values"] = self.value_head(states)
            else:
                raise NotImplementedError
        return out

    MLPPolicy.default_forward = default_forward

    orig_sac = MLPPolicy.sac_forward

    def sac_forward(self, obs, **kwargs):
        out = orig_sac(self, obs, **kwargs)
        feat = self.backbone(obs["states"])
        self._vr_anchor = torch.tanh(self.actor_mean(feat)).pow(2).sum(-1).mean()
        return out

    MLPPolicy.sac_forward = sac_forward


@__import__("torch").inference_mode()
def _ou_predict(model, env_obs, calculate_logprobs=True, calculate_values=True, return_obs=True, mode="train",
                **kwargs):
    """T056 rollout sampling with AR(1) noise. chunk actions = [u_t | eps_t] (last dim 2A; the env executes u_t and
    keeps eps_t for the next obs). Sampling uses Normal(loc, scale).sample() like the stock MLP, so rho = 0 draws the
    same u from the same RNG state."""
    import torch
    from torch.distributions.normal import Normal

    dev = next(model.parameters()).device
    states = env_obs["states"].to(dev)
    assert "ou_prev" in env_obs, "vr_ou.rho set but env obs has no ou_prev (set env.*.vla_residual.ou_obs=True)"
    prev = env_obs["ou_prev"].to(dev)
    mean, logstd = model._sample_actions(states)
    loc, scale = ou_dist(mean, logstd, prev, model.vr_ou_rho)
    probs = Normal(loc, scale)
    if mode == "train":
        u = probs.sample()
        eps = (u - mean) / torch.exp(logstd)
    elif mode == "eval":
        u = mean.clone()
        eps = torch.zeros_like(u)
    else:
        raise NotImplementedError(f"{mode=}")
    logp = probs.log_prob(u)
    if getattr(model, "value_head", None) is not None and calculate_values:
        values = model.value_head(states)
    else:
        values = torch.zeros_like(logp[..., :1])
    chunk = torch.cat([u, eps], -1).reshape(-1, model.num_action_chunks, 2 * model.action_dim)
    fi = {"action": u, "model_action": u, "ou_prev": prev}
    if return_obs:
        fi["states"] = states
    return chunk, {"prev_logprobs": logp, "prev_values": values, "forward_inputs": fi}


def _patch_sac_anchor():
    try:
        from rlinf.workers.actor.fsdp_sac_policy_worker import EmbodiedSACFSDPPolicy
    except Exception:  # pragma: no cover
        return
    if getattr(EmbodiedSACFSDPPolicy.forward_actor, "_vr", False):
        return
    orig = EmbodiedSACFSDPPolicy.forward_actor

    def forward_actor(self, batch):
        loss, entropy, metrics = orig(self, batch)
        lam = float(self.cfg.algorithm.get("vr_anchor", 0.0))
        if lam > 0:
            m = self.model.module if hasattr(self.model, "module") else self.model
            anc = getattr(m, "_vr_anchor", None)
            if anc is not None:
                loss = loss + lam * anc
                metrics["vr_anchor"] = float(anc.detach())
        return loss, entropy, metrics

    forward_actor._vr = True
    EmbodiedSACFSDPPolicy.forward_actor = forward_actor


def _patch_obs_keys():
    """EnvOutput.prepare_observations whitelists policy inputs; let the privileged expert label through."""
    from rlinf.data.schema.embodied_types import EnvOutput

    orig = EnvOutput.prepare_observations
    if getattr(orig, "_vr", False):
        return

    def prepare_observations(self, obs):
        out = orig(self, obs)
        if isinstance(obs, dict) and obs.get("expert_u") is not None:
            out["expert_u"] = obs["expert_u"]
        if isinstance(obs, dict) and obs.get("ou_prev") is not None:
            out["ou_prev"] = obs["ou_prev"]
        return out

    prepare_observations._vr = True
    EnvOutput.prepare_observations = prepare_observations


def register():
    _patch_obs_keys()
    _patch_env_cls()
    _patch_mlp()
    _patch_sac_anchor()
