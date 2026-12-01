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
        blocks = cfg.get("vr_wnorm_blocks", None)
        if blocks is not None and isinstance(model, MLPPolicy):
            _wnorm_hook(model, [int(b) for b in blocks])
        key = cfg.get("vr_expert_obs_key", None)
        if key is not None and model is not None:
            model.vr_expert_obs_key = str(key)
        return model

    get_model._vr = True
    mp.get_model = get_model

    orig_pred = MLPPolicy.predict_action_batch

    def predict_action_batch(self, env_obs, *args, **kwargs):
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
        self._vr_anchor = torch.tanh(self.actor_mean(feat)).pow(2).sum(-1).mean()
        return out

    MLPPolicy.sac_forward = sac_forward


def wnorm_blocks(w, blocks):
    """Frobenius norm of the first-layer weight [256, obs_dim] restricted to each input block (column ranges)."""
    out, c = [], 0
    for b in blocks:
        out.append(float(w[:, c:c + b].float().norm()))
        c += b
    return out


def _wnorm_hook(model, blocks):
    """T053 diagnostic: a forward pre-hook on backbone[0] appends one row to $VR_LOG_DIR/wnorm.jsonl whenever the
    first-layer weight differs from the last row this process wrote (rollout worker: once per synced update; the
    FSDP actor: per optimizer step). Read-only; skipped when the weight is not the plain [256, sum(blocks)] matrix."""
    import json
    import os
    import time

    import torch

    lin = model.backbone[0]
    st = dict(last=None, n=0)
    path = os.path.join(os.environ.get("VR_LOG_DIR", "."), "wnorm.jsonl")

    def hook(mod, inp):
        try:
            w = mod.weight
            if w.dim() != 2 or w.shape[1] != sum(blocks):
                return
            with torch.no_grad():
                fro = wnorm_blocks(w.detach(), blocks)
            if st["last"] == fro:
                return
            st["last"] = fro
            if st["n"] == 0 and not torch.is_grad_enabled():  # rollout worker's init weight -> ckpt drift vs init
                import numpy as np

                np.save(os.path.join(os.path.dirname(path), f"wnorm_init_w_{os.getpid()}.npy"),
                        w.detach().float().cpu().numpy())
            row = dict(pid=os.getpid(), n=st["n"], t=time.time(), grad=torch.is_grad_enabled(), blocks=blocks,
                       fro=fro, per_col=[f / math.sqrt(b) for f, b in zip(fro, blocks)])
            st["n"] += 1
            with open(path, "a") as f:
                f.write(json.dumps(row) + "\n")
        except Exception as e:  # diagnostic only: never break the forward
            print(f"[vr_wnorm] skipped: {e!r}", flush=True)

    lin.register_forward_pre_hook(hook)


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
        return out

    prepare_observations._vr = True
    EnvOutput.prepare_observations = prepare_observations


def register():
    _patch_obs_keys()
    _patch_env_cls()
    _patch_mlp()
    _patch_sac_anchor()
