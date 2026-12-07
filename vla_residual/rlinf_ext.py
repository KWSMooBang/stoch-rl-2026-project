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
  env VR_PORT_RANGE="lo-hi"              -> Cluster.find_free_port within [lo, hi] (T062/T065 concurrent runs)
  env VR_GRPO_LOG=1 (+ VR_LOG_DIR)       -> T067: the "grpo" advantage fn also appends one row per update to
                                            $VR_LOG_DIR/grpo_groups.jsonl (group size, per-group scores, fraction
                                            of groups whose outcomes are not all equal, step-0 advantages).
                                            Logging only: inputs / outputs of the advantage fn are unchanged.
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
            if str(env_cfg.vla_residual.get("backend", "maniskill")) == "robotwin":  # T058
                from vla_residual.rt_core import ResidualRoboTwinEnv

                return ResidualRoboTwinEnv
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


def _patch_port_range():
    """T062/T065: VR_PORT_RANGE="lo-hi" -> Cluster.find_free_port draws from [lo, hi] instead of the OS ephemeral range.

    RLinf picks gloo rendezvous ports by probe-and-release and serializes picks only inside one Ray cluster (a Ray-actor
    port lock), so concurrent runs (one Ray cluster each) on this host could pick the same port. Each run script gives
    its GPU a disjoint block below the ephemeral range. Unset -> stock behavior.
    """
    import os

    rng = os.environ.get("VR_PORT_RANGE")
    if not rng:
        return
    import random
    import socket

    from rlinf.scheduler.cluster.cluster import Cluster

    lo, hi = (int(x) for x in rng.split("-"))

    def find_free_port(cls, max_port_num=None):
        top = hi if max_port_num is None else min(hi, max_port_num)
        ports = list(range(lo, top + 1))
        random.shuffle(ports)
        for port in ports:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sk:
                try:
                    sk.bind(("", port))
                except OSError:
                    continue
            return port
        raise RuntimeError(f"no free port in VR_PORT_RANGE {lo}-{top}")

    if not getattr(Cluster.find_free_port, "_vr", False):
        find_free_port._vr = True
        Cluster.find_free_port = classmethod(find_free_port)


def _patch_grpo_log():
    import json
    import os
    import time

    import rlinf.algorithms.advantages  # noqa: F401  (registers "grpo")
    from rlinf.algorithms import registry

    if os.environ.get("VR_GRPO_LOG", "0") != "1" or not os.environ.get("VR_LOG_DIR"):
        return
    orig = registry.ADV_REGISTRY.get("grpo")
    if orig is None or getattr(orig, "_vr", False):
        return
    calls = [0]

    def grpo_logged(**kwargs):
        adv, ret = orig(**kwargs)
        try:
            g = int(kwargs["group_size"])
            sc = kwargs["rewards"].detach().float().reshape(-1, g).cpu()
            sig = (sc.max(1).values != sc.min(1).values)
            a0 = adv.detach().float().reshape(adv.shape[0], -1)[0].cpu()
            calls[0] += 1
            row = dict(call=calls[0], resume_step=int(os.environ.get("RT_RESUME_STEP", "0")), group_size=g,
                       n_groups=int(sc.shape[0]), frac_signal=float(sig.float().mean()),
                       score_mean=float(sc.mean()), scores=[[round(float(v), 4) for v in r] for r in sc],
                       adv0=[round(float(v), 5) for v in a0], wall=round(time.time(), 1))
            with open(os.path.join(os.environ["VR_LOG_DIR"], "grpo_groups.jsonl"), "a") as f:
                f.write(json.dumps(row) + "\n")
        except Exception as e:  # logging must never break training
            print(f"[rlinf_ext] grpo log failed: {e!r}", flush=True)
        return adv, ret

    grpo_logged._vr = True
    registry.ADV_REGISTRY["grpo"] = grpo_logged


def register():
    _patch_grpo_log()
    _patch_port_range()
    _patch_obs_keys()
    _patch_env_cls()
    _patch_mlp()
    _patch_sac_anchor()
