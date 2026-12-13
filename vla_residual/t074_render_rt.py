"""T074: rollout frames for the presentation video, RoboTwin adjust_bottle + DR (rand), pi0.5 base vs residual.

Exactly the held-out evaluation setting (T059/T064/T073 in-training eval = final_eval.py):
  ResidualRoboTwinEnv, split eval, dr rand, eval_noise_rep 0 (pi0.5 noise deterministic per (seed, decision)),
  ignore_terminations (all 4 decisions run), residual u = actor mean (deterministic), base = u 0 (exact base chunk).
The env class / pi0.5 / recorder are used unchanged; only the episode seed list is fixed (env._draw_seeds) and,
with --render 1, a frame hook is put around the task's check_success (called once per physics step inside
RoboTwin's control loop) that takes pictures with cameras the policy never sees:
  head  : a NEW 640x480 camera at the head camera's pose with the same fovy (37 deg; policy head camera = 320x240)
  obs   : RoboTwin's existing 640x480 observer camera (third-person, never used by the policy here)
  front : a NEW 640x480 camera facing the robot across the table (pos (0, 0.40, 1.22) -> (0, -0.20, 0.85), fovy 60)
Frames every --every physics steps (timestep 1/250 s) + one at each decision start, as JPEG.
Outputs per (name, seed): <out>/<name>/s<seed>/{head,obs}/%05d.jpg and meta.json (decision-start frame indices,
per-frame success-now flag, success_once / success_at_end, executed chunks a and base chunks a_base as lists).
Policy-side outcome check: --render 0 runs the same episodes without the hook (meta only) -> compare.
usage: vla_residual/t074_py.sh vla_residual/t074_render_rt.py --policy <full_weights.pt|init> --name grpo30 \
         --seeds 100100042,100100033,100100052,100100034 --render 1 --out /workspace/data0/t074/rt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vla_residual import rt_core as R  # noqa: E402
from vla_residual.t060_decomp import load_policy  # noqa: E402

ENV_YAML = Path(__file__).resolve().parent / "configs/env/vla_residual_robotwin.yaml"


def make_eval_env(B):
    from omegaconf import OmegaConf

    y = OmegaConf.load(ENV_YAML).vla_residual
    cfg = OmegaConf.create({"seed": 1000, "auto_reset": False, "ignore_terminations": True, "group_size": 1,
                            "video_cfg": {}, "vla_residual": {
                                "split": "eval", "exec_len": int(y.exec_len), "max_decisions": int(y.max_decisions),
                                "dr": str(y.dr), "alpha": list(y.alpha), "squash": "tanh", "n_eval": int(y.n_eval),
                                "eval_noise_rep": int(y.eval_noise_rep), "seed_group": 0}})
    return R.ResidualRoboTwinEnv(cfg, B, 0, 1, None)


def look_at(scene, name, pos, tgt, fovy_deg, w=640, h=480):
    import sapien

    pos, tgt = np.asarray(pos, float), np.asarray(tgt, float)
    f = tgt - pos
    f /= np.linalg.norm(f)
    left = np.cross([0, 0, 1], f)
    left /= np.linalg.norm(left)
    M = np.eye(4)
    M[:3, :3] = np.stack([f, left, np.cross(f, left)], 1)
    M[:3, 3] = pos
    c = scene.add_camera(name=name, width=w, height=h, fovy=np.deg2rad(fovy_deg), near=0.05, far=100)
    c.entity.set_pose(sapien.Pose(M))
    return c


class FrameHook:
    """Pictures from the extra head camera + observer camera every `every` physics steps (read-only)."""

    def __init__(self, task, outdir, every, w=640, h=480):
        import sapien

        self.task, self.every, self.out = task, every, Path(outdir)
        cams = task.cameras
        head = cams.static_camera_list[cams.head_camera_id]
        fovy = float(head.fovy) if hasattr(head, "fovy") else np.deg2rad(37)
        self.head = task.scene.add_camera(name="t074_head_hr", width=w, height=h, fovy=fovy, near=0.1, far=100)
        self.head.entity.set_pose(sapien.Pose(head.entity.get_pose().p, head.entity.get_pose().q))
        self.cams = {"head": self.head, "obs": cams.observer_camera,
                     "front": look_at(task.scene, "t074_front", (0.0, 0.40, 1.22), (0.0, -0.20, 0.85), 60, w, h)}
        for k in self.cams:
            (self.out / k).mkdir(parents=True, exist_ok=True)
        self.n, self.k, self.succ, self.step_of = 0, 0, [], []
        inner = task.check_success
        self.inner = inner

        def check_success():
            r = inner()
            self.k += 1
            if self.k % self.every == 0:
                self.shoot()
            return r

        task.check_success = check_success

    def shoot(self):
        from PIL import Image

        t = self.task
        t._update_render()
        for k, c in self.cams.items():
            c.take_picture()
            rgb = (c.get_picture("Color")[:, :, :3] * 255).clip(0, 255).astype(np.uint8)
            Image.fromarray(rgb).save(self.out / k / f"{self.n:05d}.jpg", quality=93)
        self.succ.append(bool(t._rt_orig_cs()))
        self.step_of.append(self.k)
        self.n += 1


def run(env, pol, seeds, render, every, outroot, name, mlp_device="cpu"):
    B = env.B
    assert len(seeds) == B
    env._draw_seeds = lambda n: torch.tensor(seeds[:n], dtype=torch.long)
    obs, _ = env.reset()
    assert env.seeds.tolist() == seeds
    hooks = [None] * B
    if render:
        for i in range(B):
            hooks[i] = FrameHook(env.rt.venv.envs[i].task, Path(outroot) / name / f"s{seeds[i]}", every)
    dstart = [[] for _ in range(B)]
    a_l, ab_l, u_l, any_l = [[] for _ in range(B)], [[] for _ in range(B)], [[] for _ in range(B)], []
    for d in range(env.max_dec):
        st = obs["states"].float().to(mlp_device)
        with torch.no_grad():
            mu, _ = pol(st)
        mu = mu.cpu()
        u = mu  # eval: deterministic residual mean
        sq = torch.tanh(u.to(env.device))
        base = env.a_base[:, :env.E]
        raw = base + (env.alpha * sq)[:, None]
        lo = torch.minimum(env.rt.lo.to(env.device), base)
        hi = torch.maximum(env.rt.hi.to(env.device), base)
        a = torch.maximum(torch.minimum(raw, hi), lo)  # = what chunk_step executes (recomputed for the log)
        for i in range(B):
            ab_l[i].append(base[i].cpu().numpy().tolist())
            a_l[i].append(a[i].cpu().numpy().tolist())
            u_l[i].append(u[i].cpu().numpy().tolist())
            if hooks[i] is not None:
                dstart[i].append(hooks[i].n)
                hooks[i].shoot()
        obs_l, r, te, tr, inf = env.chunk_step(u.detach()[:, None].to(env.device))
        obs = obs_l[0]
        any_l.append(inf[0]["episode"]["success_once"].cpu().tolist())
    once = env.success_once.cpu().tolist()
    end = inf[0]["episode"]["success_at_end"].cpu().tolist()
    rows = []
    for i in range(B):
        h = hooks[i]
        if h is not None:
            h.shoot()  # final frame
        m = dict(name=name, seed=seeds[i], success_once=bool(once[i]), success_at_end=bool(end[i]),
                 once_after_dec=[bool(x[i]) for x in any_l], instr=str(env.rt.instr[i]), render=bool(render), mlp_device=mlp_device,
                 every=every, timestep=1 / 250, n_frames=h.n if h else 0, dec_start_frame=dstart[i],
                 succ_now=h.succ if h else [], phys_step=h.step_of if h else [], a=a_l[i], a_base=ab_l[i], u=u_l[i])
        d = Path(outroot) / name / f"s{seeds[i]}"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"meta_render{int(render)}.json").write_text(json.dumps(m))
        rows.append(m)
        print(f"[t074-rt] {name} seed {seeds[i]} render={render} once={once[i]} end={end[i]} "
              f"frames={m['n_frames']} instr={m['instr'][:60]}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--render", type=int, nargs="+", default=[1])
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--mlp_device", default="cpu", help="cpu (= t060_decomp) or cuda (= RLinf rollout worker)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R.setup_env_vars()
    seeds = [int(s) for s in a.seeds.split(",")]
    pol = load_policy(a.policy).to(a.mlp_device)
    env = make_eval_env(len(seeds))
    t0 = time.time()
    for rflag in a.render:
        tr = time.time()
        run(env, pol, seeds, rflag, a.every, a.out, a.name, a.mlp_device)
        print(f"[t074-rt] {a.name} render={rflag} wall {time.time() - tr:.0f}s", flush=True)
    print(f"[t074-rt] {a.name} total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
