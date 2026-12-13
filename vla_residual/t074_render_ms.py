"""T074: rollout frames for the presentation video, ManiSkill PutOnPlateInScene25Main-v3 (WidowX), pi0.5 base vs
the T022 E2 GRPO residual (t022-grpo-s0 global_step_27 = T064 ms-g0).

Held-out evaluation setting of T022 / T064 (as eval_t036.heldout): ResidualVLAEnv eval split, env seed 1000,
32 GPU-parallel slots = held-out ids [:32] (T064 rescue eid 467203 is slot 30 of this block), ignore_terminations
(16 decisions x K=5 control steps at 5 Hz), pi0.5 noise per (episode id, decision, rep 0), residual u = actor mean
(MLPPolicy._sample_actions mean), base = u 0.
Frames (--render 1): a hook around the ManiSkill scene's physics step (sim 500 Hz) captures every --every substeps
(default 20 -> 25 fps sim time) after a read-only GPU state fetch:
  main   : the policy camera "3rd_view_camera" (640x480, green-screen overlay, = main_images)
  render : the human render camera "render_camera" (512x512, plain simulation, never seen by the policy)
Only the slots listed in --slots are written. --render 0 runs the same block without the hook (outcome check).
Outputs per (name, eid): <out>/<name>/e<eid>/{main,render}/%05d.jpg + meta_render<r>.json (same keys as the
RoboTwin meta: dec_start_frame, succ_now, success_once/at_end, a/a_base/u).
usage: vla_residual/t074_ms_py.sh vla_residual/t074_render_ms.py --policy <full_weights.pt|init> --name grpo27 \
         --eids 467203 --render 0 1 --out /workspace/data0/t074/ms
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RC_POLICY_MB", "8")

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

EVAL_SEED, BATCH = 1000, 32


def make_env():
    from vla_residual import core as V
    from vla_residual.validate import make_cfg

    cfg = make_cfg("eval", n_eval=V.N_EVAL_DEFAULT, auto_reset=False, ignore_term=True)
    cfg.seed = EVAL_SEED
    return V.ResidualVLAEnv(cfg, BATCH, 0, 1, None)


def load_actor(path, device):
    from rlinf.models.embodiment.mlp_policy.mlp_policy import MLPPolicy
    from vla_residual import core as V

    if path == "init":
        return None
    m = MLPPolicy(V.OBS_DIM, V.ACT_DIM, num_action_chunks=1, add_value_head=False, add_q_head=False)
    m.load_state_dict(torch.load(path, map_location="cpu"), strict=True)
    return m.to(device).float().eval()


class SubstepHook:
    def __init__(self, env, slots, outdirs, every):
        self.ub = env.inner.env.unwrapped
        self.scene = self.ub.scene
        self.slots, self.out, self.every = slots, outdirs, every
        for d in outdirs:
            for c in ("main", "render"):
                (d / c).mkdir(parents=True, exist_ok=True)
        self.n, self.k, self.succ = 0, 0, [[] for _ in slots]
        orig = self.scene.step
        self.orig = orig

        def step():
            orig()
            self.k += 1
            if self.k % self.every == 0:
                self.shoot()

        self.scene.step = step

    def remove(self):
        self.scene.step = self.orig

    @torch.no_grad()
    def shoot(self):
        from PIL import Image

        ub = self.ub
        if ub.gpu_sim_enabled:
            self.scene._gpu_fetch_all()  # read-only: GPU sim state -> pose buffers the renderer reads
        mode = ub._obs_mode
        ub._obs_mode = "rgb+segmentation"
        try:
            main = ub._get_obs_sensor_data()["3rd_view_camera"]["rgb"]
        finally:
            ub._obs_mode = mode
        ren = ub.render_rgb_array("render_camera")
        succ = ub.evaluate()["success"]
        for j, (s, d) in enumerate(zip(self.slots, self.out)):
            Image.fromarray(main[s].to(torch.uint8).cpu().numpy()[..., :3]).save(d / "main" / f"{self.n:05d}.jpg",
                                                                                 quality=93)
            Image.fromarray(ren[s].to(torch.uint8).cpu().numpy()[..., :3]).save(d / "render" / f"{self.n:05d}.jpg",
                                                                                quality=93)
            self.succ[j].append(bool(succ[s]))
        self.n += 1


@torch.no_grad()
def run(env, actor, eids_want, render, every, outroot, name):
    from vla_residual import core as V

    obs, _ = env.reset()
    eids = env.eids.clone().tolist()
    slots = [eids.index(e) for e in eids_want]
    outdirs = [Path(outroot) / name / f"e{e}" for e in eids_want]
    hook = SubstepHook(env, slots, outdirs, every) if render else None
    dstart, a_l, ab_l, u_l = [], [[] for _ in slots], [[] for _ in slots], [[] for _ in slots]
    once_after = [[] for _ in slots]
    B = env.num_envs
    if hook:
        hook.shoot()  # initial frame
    for d in range(V.T_DEC):
        st = obs["states"].to(env.device).float()
        u = actor._sample_actions(st)[0] if actor is not None else torch.zeros(B, V.ACT_DIM, device=env.device)
        s = torch.tanh(u)
        a = (env.a_base + (env.alpha * s)[:, None]).clamp(env.lo, env.hi)  # = executed (recomputed for the log)
        for j, sl in enumerate(slots):
            ab_l[j].append(env.a_base[sl].cpu().numpy().tolist())
            a_l[j].append(a[sl].cpu().numpy().tolist())
            u_l[j].append(u[sl].cpu().numpy().tolist())
        if hook:
            dstart.append(hook.n - 1)  # last frame shot = state at this decision start
        o, r, te, tr, inf = env.chunk_step(u[:, None])
        obs = o[0]
        for j, sl in enumerate(slots):
            once_after[j].append(bool(inf[0]["episode"]["success_once"][sl]))
    if hook:
        hook.remove()
    ep = inf[0]["episode"]
    blk_once = ep["success_once"].float().mean().item()
    rows = []
    for j, (e, sl) in enumerate(zip(eids_want, slots)):
        m = dict(name=name, seed=e, slot=sl, success_once=bool(ep["success_once"][sl]),
                 success_at_end=bool(ep["success_at_end"][sl]), once_after_dec=once_after[j],
                 instr=str(env.inner.instruction[sl]) if hasattr(env.inner, "instruction") else "",
                 render=bool(render), every=every, timestep=1 / 500, n_frames=hook.n if hook else 0,
                 dec_start_frame=dstart, succ_now=hook.succ[j] if hook else [], a=a_l[j], a_base=ab_l[j], u=u_l[j],
                 block_success_once=blk_once)
        outdirs[j].mkdir(parents=True, exist_ok=True)
        (outdirs[j] / f"meta_render{int(render)}.json").write_text(json.dumps(m))
        rows.append(m)
        print(f"[t074-ms] {name} eid {e} slot {sl} render={render} once={m['success_once']} "
              f"end={m['success_at_end']} frames={m['n_frames']} block_once={blk_once:.3f} instr={m['instr'][:60]}",
              flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--eids", required=True)
    ap.add_argument("--render", type=int, nargs="+", default=[1])
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from repcritic import rc_common as C

    C.setup_env_vars()
    env = make_env()
    actor = load_actor(a.policy, env.device)
    eids = [int(e) for e in a.eids.split(",")]
    t0 = time.time()
    for rflag in a.render:
        tr = time.time()
        run(env, actor, eids, rflag, a.every, a.out, a.name)
        print(f"[t074-ms] {a.name} render={rflag} wall {time.time() - tr:.0f}s", flush=True)
    print(f"[t074-ms] {a.name} total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
