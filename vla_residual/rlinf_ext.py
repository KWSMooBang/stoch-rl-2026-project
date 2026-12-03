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
  actor.model.vr_gate {tau,temp,scale,init_logstd} -> T036 G2 learned competence gate (vla_residual/gate_model.py): cfg
                                            obs_dim/action_dim are the E2 values + 1; the 7-D residual MLP is the
                                            E2 MLP on states[:, :obs_dim-1]; the 8th action mean is a 3-parameter
                                            linear gate logit on [V_hat, t/16] initialised to G1.
  algorithm.vr_anchor (float)            -> SAC/CrossQ actor loss += vr_anchor * mean ||tanh(mu)||^2 (T011 lesson)
"""
from __future__ import annotations

import json
import math
import os
import time

_DIAG = {"n": 0, "markers": set()}


def _marker(name):
    """T057: touch $VR_LOG_DIR/<name>.<pid> once per process (proves a patched code path ran in a Ray worker)."""
    if name in _DIAG["markers"]:
        return
    _DIAG["markers"].add(name)
    d = os.environ.get("VR_LOG_DIR")
    if d:
        with open(os.path.join(d, f"{name}.{os.getpid()}"), "w") as f:
            f.write(f"{time.time()}\n")


def _diag_actor(model, feat, mu, out):
    """T057 (VR_DIAG=1): per actor update, stats of the SAC policy on the sampled batch -> $VR_LOG_DIR/sac_diag.jsonl."""
    _marker("sac_forward_grad")
    d = os.environ.get("VR_LOG_DIR")
    if not d or os.environ.get("VR_DIAG", "0") != "1":
        return
    import torch

    _DIAG["n"] += 1
    with torch.no_grad():
        lo, hi = model.logstd_range
        ls = lo + 0.5 * (hi - lo) * (torch.tanh(model.actor_logstd(feat)) + 1)
        tmu = torch.tanh(mu)
        logp = out[1]
        logp = logp.sum(-1) if logp.ndim > 1 else logp
        row = dict(n=_DIAG["n"], t=round(time.time(), 2),
                   tmu_abs=[round(float(x), 5) for x in tmu.abs().mean(0)],
                   tmu_sq=round(float(tmu.pow(2).sum(-1).mean()), 6),
                   tmu_abs_max=round(float(tmu.abs().max()), 5),
                   logstd=[round(float(x), 4) for x in ls.mean(0)],
                   logp=round(float(logp.mean()), 4),
                   s_abs=[round(float(x), 5) for x in out[0].abs().mean(0).reshape(-1)[: mu.shape[-1]]])
    with open(os.path.join(d, f"sac_diag.{os.getpid()}.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")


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


def _patch_mlp():
    import torch
    import rlinf.models.embodiment.mlp_policy as mp
    from rlinf.models.embodiment.mlp_policy.mlp_policy import MLPPolicy

    if getattr(mp.get_model, "_vr", False):
        return
    orig_get = mp.get_model

    def get_model(cfg, torch_dtype=torch.bfloat16):
        built = None
        if cfg.get("vr_gate", None) is not None:
            from vla_residual.gate_model import build_plain, finish

            model = built = build_plain(cfg, orig_get, torch_dtype)
        else:
            model = orig_get(cfg, torch_dtype)
        vi = cfg.get("vr_init", None)
        if vi is not None and isinstance(model, MLPPolicy):
            lr_ = vi.get("logstd_range", None)  # T057: SAC/CrossQ state-dependent log-std bounds (stock (-5, 2))
            if lr_ is not None and not model.independent_std:
                model.logstd_range = (float(lr_[0]), float(lr_[1]))
            with torch.no_grad():
                if vi.get("zero_last", False):
                    model.actor_mean.weight.zero_()
                    model.actor_mean.bias.zero_()
                ls = vi.get("init_logstd", None)
                if ls is not None:
                    if model.independent_std:
                        model.actor_logstd.fill_(float(ls))
                    else:  # logstd = lo + 0.5 (hi - lo) (tanh(x) + 1)
                        lo, hi = model.logstd_range
                        y = 2 * (float(ls) - lo) / (hi - lo) - 1
                        model.actor_logstd.weight.zero_()
                        model.actor_logstd.bias.fill_(math.atanh(max(-0.999, min(0.999, y))))
        if built is not None:  # after vr_init (which addresses the plain MLP's actor_mean / actor_logstd)
            model = finish(cfg, built)
        if model is not None and cfg.get("vr_anchor", None) is not None:
            model.vr_anchor_lam = float(cfg.get("vr_anchor"))
        key = cfg.get("vr_expert_obs_key", None)
        if key is not None and model is not None:
            model.vr_expert_obs_key = str(key)
        return model

    get_model._vr = True
    mp.get_model = get_model

    orig_pred = MLPPolicy.predict_action_batch

    def predict_action_batch(self, env_obs, *args, **kwargs):
        mf = os.environ.get("VR_EVAL_MODE_FILE")  # T057: driver-controlled stochastic evaluation
        if mf and kwargs.get("mode") == "eval" and os.path.exists(mf):
            with open(mf) as f:
                if f.read().strip() == "train":
                    kwargs["mode"] = "train"
        chunk_actions, result = orig_pred(self, env_obs, *args, **kwargs)
        key = getattr(self, "vr_expert_obs_key", None)
        if key is not None:
            a = env_obs[key].to(chunk_actions.device, chunk_actions.dtype)
            a = a.reshape(chunk_actions.shape[0], -1)
            result["forward_inputs"]["action"] = a.clone()
            result["forward_inputs"]["model_action"] = a.clone()
            chunk_actions = a.reshape(chunk_actions.shape)
        return chunk_actions, result

    MLPPolicy.predict_action_batch = predict_action_batch

    orig_sac = MLPPolicy.sac_forward

    def sac_forward(self, obs, **kwargs):
        out = orig_sac(self, obs, **kwargs)
        feat = self.backbone(obs["states"])
        mu = self.actor_mean(feat)
        tmu2 = torch.tanh(mu).pow(2).sum(-1)
        self._vr_anchor = tmu2.mean()
        self._vr_anchor_rows = tmu2[:, None]  # T057: per-sample anchor for the Q-side injection below
        if torch.is_grad_enabled():  # actor update (critic target / alpha passes run under no_grad)
            _diag_actor(self, feat, mu, out)
        return out

    MLPPolicy.sac_forward = sac_forward

    # T057 fix: the actor-class patch below (algorithm.vr_anchor) never reached the Ray actor instance in T022 (no
    # actor/vr_anchor metric was ever logged). The anchor now rides on the model: the SAC/CrossQ actor loss is
    # alpha*log_pi - min_q Q(s, pi); forward_actor is the only caller that passes detach_encoder=True, so returning
    # Q - lam*||tanh mu||^2 there adds exactly +lam*||tanh mu||^2 to the actor loss (critic passes are untouched).
    for name in ("sac_q_forward", "crossq_q_forward"):
        orig_q = getattr(MLPPolicy, name)

        def q_forward(self, *args, _orig=orig_q, **kwargs):
            out = _orig(self, *args, **kwargs)
            lam = float(getattr(self, "vr_anchor_lam", 0.0))
            if lam > 0 and kwargs.get("detach_encoder", False) and getattr(self, "_vr_anchor_rows", None) is not None:
                anc = self._vr_anchor_rows
                if isinstance(out, tuple):
                    out = (out[0] - lam * anc,) + tuple(out[1:])
                else:
                    out = out - lam * anc
                _marker("anchor_model_hit")
            return out

        setattr(MLPPolicy, name, q_forward)


def _patch_sac_anchor():
    try:
        from rlinf.workers.actor.fsdp_sac_policy_worker import EmbodiedSACFSDPPolicy
    except Exception:  # pragma: no cover
        return
    if getattr(EmbodiedSACFSDPPolicy.forward_actor, "_vr", False):
        return
    orig = EmbodiedSACFSDPPolicy.forward_actor

    def forward_actor(self, batch):
        _marker("anchor_class_hit")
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
        return out

    prepare_observations._vr = True
    EnvOutput.prepare_observations = prepare_observations


def register():
    _patch_obs_keys()
    _patch_env_cls()
    _patch_mlp()
    _patch_sac_anchor()
