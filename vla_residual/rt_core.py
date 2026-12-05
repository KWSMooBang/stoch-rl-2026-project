"""T058: frozen pi0.5 (RLinf-Pi05-RoboTwin-SFT-adjust_bottle) inside a RoboTwin env -> "MLP policy env" for RLinf
residual RL (PPO / GRPO), the RoboTwin / aloha-agilex port of vla_residual/core.py (T022 E2 design).

One RL step = one pi0.5 decision: pi0.5 generates H=50 absolute joint targets (aloha-agilex, 14-D:
[left 6 joints (rad), left gripper (0 closed .. 1 open), right 6 joints, right gripper]); the first E (= exec_len)
are executed by RoboTwin as one TOPP-timed trajectory. Episode = max_decisions decisions (E * max_decisions = 200
actions, RoboTwin step_lim of the SFT eval).
    a_exec[k] = clip(a_base[k] + alpha * tanh(u), [min(lo, a_base[k]), max(hi, a_base[k])])  k = 0..E-1
    (same Delta for the whole chunk; lo/hi = URDF arm joint limits, gripper [0, 1]; widened so u = 0 is exactly base)
Observation "states" (float32, OBS_DIM = 2048 + 14 + 3*14 + 1 = 2105):
    [ standardized VLM layer-17 head-camera image-token mean (clip +-5) | qpos (14) |
      base chunk summary: (a_base[k] - qpos) / SUM_SCALE for k in (0, E//2, E-1) | t / T ]
Success (RoboTwin check_success) is recorded at every sim step WITHOUT RoboTwin's latch: stock RoboTwin freezes the
episode at the first success, which makes success_at_end == success_once. Here the robot keeps executing, so
success_once = success at any sim step so far, success_at_end = success at the last sim step of the episode.
Reward: sparse, +1 on the decision in which success first happens; train: terminated there (E2); eval: ignore.
Episode seeds: eval = RLinf eval_seeds.json[adjust_bottle].success_seeds[:n_eval] (fixed, paired), train = uniform
from train_seeds.json success_seeds (GRPO: one seed per group of group_size envs -> identical initial scene).
Instruction: deterministic per seed from the episode's own info (stock RoboTwin builds it from the previous seed's
info with the unseeded global RNG).
pi0.5 initial noise: eval deterministic per (seed, decision, rep); train from the env generator.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
RLINF = Path(os.environ.get("RC_RLINF", str(REPO / "third_party" / "RLinf")))
RT_ROOT = Path(os.environ.get("RT_ROBOTWIN", "/workspace/data0/t058/RoboTwin"))
CKPT = os.environ.get("RT_CKPT", "/workspace/data0/t058/ckpt/RLinf-Pi05-RoboTwin-SFT-adjust_bottle")
TASK = "adjust_bottle"
FEAT_LAYER = 17
FEAT_DIM = 2048
ADIM = 14
H = 50
NUM_DENOISE = 5
STEP_LIM = 200
GRIP = (6, 13)
OBS_DIM = FEAT_DIM + ADIM + 3 * ADIM + 1  # 2105
SUM_SCALE = torch.tensor([0.2] * 6 + [1.0] + [0.2] * 6 + [1.0])
FEAT_STATS = REPO / "vla_residual/feat_stats_rt_vlm17_head.npz"
SEEDS_DIR = RLINF / "rlinf/envs/sim/robotwin/seeds"

DR_CLEAN = dict(random_background=False, cluttered_table=False, clean_background_rate=1, random_head_camera_dis=0,
                random_table_height=0, random_light=False, crazy_random_light_rate=0)
DR_RAND = dict(random_background=True, cluttered_table=True, clean_background_rate=0.02, random_head_camera_dis=0,
               random_table_height=0.03, random_light=True, crazy_random_light_rate=0.02)
DR_PRESETS = {"clean": DR_CLEAN, "rand": DR_RAND,
              "clutter": dict(DR_CLEAN, cluttered_table=True),
              "light": dict(DR_CLEAN, random_light=True, crazy_random_light_rate=0.02),
              "bg": dict(DR_CLEAN, random_background=True, clean_background_rate=0.02)}


def setup_env_vars():
    """GPU guard (T058: physical GPU 0 only unless VR_ALLOWED_GPUS says otherwise) + import paths."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    allowed = os.environ.get("VR_ALLOWED_GPUS", "0").split()
    if cvd not in allowed:
        raise SystemExit(f"[rt_core] CUDA_VISIBLE_DEVICES must be one of {allowed}, got {cvd!r}")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("ROBOT_PLATFORM", "ALOHA")
    os.environ["ASSETS_PATH"] = str(RT_ROOT)
    os.environ.setdefault("EMBODIED_PATH", str(RLINF / "examples/embodiment"))
    for p in (str(RT_ROOT), str(RLINF)):
        if p not in sys.path:
            sys.path.insert(0, p)


def load_seeds(split):
    f = SEEDS_DIR / ("eval_seeds.json" if split == "eval" else "train_seeds.json")
    return [int(s) for s in json.load(open(f))[TASK]["success_seeds"]]


# ---------------------------------------------------------------- frozen pi0.5 + feature hook
def model_cfg(path=CKPT):
    from omegaconf import OmegaConf

    return OmegaConf.create({
        "model_path": path, "model_type": "openpi", "precision": None, "pi05": True, "is_lora": False,
        "num_action_chunks": H, "action_dim": ADIM, "use_proprio": True, "num_steps": NUM_DENOISE,
        "add_value_head": False,
        "openpi": {"task": "eval", "config_name": "pi05_aloha_robotwin", "num_images_in_input": 3,
                   "action_chunk": H, "num_steps": NUM_DENOISE, "action_env_dim": ADIM, "model_action_dim": 32,
                   "paligemma_variant": "gemma_2b", "action_expert_variant": "gemma_300m", "max_token_len": 200,
                   "torch_compile": False, "add_value_head": False, "value_after_vlm": False,
                   "noise_level": 0.3, "noise_method": "flow_sde", "train_expert_only": True,
                   "value_vlm_mode": "mean_token", "detach_critic_input": True},
    })


class FrozenPi05:
    """Frozen pi0.5 RoboTwin SFT; act() returns the H x 14 absolute joint chunk and the pooled layer-17 head-image
    feature computed in the same forward (observe-only hook)."""

    def __init__(self, device="cuda"):
        from rlinf.models.embodiment.openpi import get_model

        m = get_model(model_cfg()).to(device)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        self.m = m
        self.device = next(m.parameters()).device
        self.noise_shape = (m.action_horizon, m.action_dim)
        self._rec, self._x, self._pm = False, None, None
        m.llm.layers[FEAT_LAYER].register_forward_hook(self._hook)
        orig = m.build_prefix_cache

        def bpc(observation):
            out = orig(observation)
            if self._rec:
                self._pm = out[1].detach()
            return out

        m.build_prefix_cache = bpc
        self.f_mean = self.f_std = None
        if FEAT_STATS.exists():
            st = np.load(FEAT_STATS)
            self.f_mean = torch.as_tensor(st["mean"], device=self.device)
            self.f_std = torch.as_tensor(st["std"], device=self.device)

    def _hook(self, mod, inp, out):
        if self._rec and out[0][0] is not None:
            self._x = out[0][0].detach()

    def _pool(self):
        # prefix = [head 256 | left wrist 256 | right wrist 256 | prompt]; slot 0 = head camera
        pm, x = self._pm, self._x
        assert bool(pm[:, :256].all()), "head-camera slot not fully valid"
        return x[:, :256].float().mean(1)

    def noise(self, n, gen):
        return torch.randn(n, *self.noise_shape, generator=gen)

    @torch.no_grad()
    def act(self, obs, noise):
        """obs: RoboTwinEnv extracted obs (subset). Returns (actions [B,H,14] f32, raw feature [B,2048])."""
        import dataclasses

        from torch.utils._pytree import tree_map

        from rlinf.models.embodiment.openpi.transforms.apply import apply_output_transform

        m = self.m
        observation = m.env_obs_to_observation(obs)
        B = observation.state.shape[0]
        mb = int(os.environ.get("RC_POLICY_MB", "8"))
        outs, feats = [], []
        for s in range(0, B, mb):
            sl = slice(s, min(B, s + mb))
            sub = dataclasses.replace(observation, **{
                f.name: tree_map(lambda x: x[sl] if isinstance(x, torch.Tensor) else x, getattr(observation, f.name))
                for f in dataclasses.fields(observation)})
            self._rec = True
            try:
                outs.append(m.sample_actions(sub, num_steps=m.num_steps, noise=noise[sl].to(self.device)))
            finally:
                self._rec = False
            feats.append(self._pool())
        macts = torch.cat(outs, 0)
        acts = apply_output_transform(m._output_transform_fn, {"actions": macts, "state": observation.state},
                                      action_chunk=None)["actions"].to(torch.float32)
        f = torch.cat(feats, 0)
        if os.environ.get("RT_EMPTY_CACHE", "1") == "1":  # hand cached blocks back for the per-env ray-tracing renderers
            del outs, macts, observation
            torch.cuda.empty_cache()
        return acts[:, :, :ADIM], f

    def standardize(self, f):
        if self.f_mean is None:
            return torch.zeros_like(f)
        return ((f - self.f_mean) / self.f_std).clamp(-5, 5)


_VLA = None
_INNER = {}


def get_vla():
    global _VLA
    if _VLA is None:
        _VLA = FrozenPi05()
    return _VLA


# ---------------------------------------------------------------- RoboTwin inner env
def inner_cfg(num_envs, dr="clean", save_dir="/tmp/t058_rt"):
    from omegaconf import OmegaConf

    return OmegaConf.create({
        "env_type": "robotwin", "total_num_envs": num_envs, "auto_reset": False, "ignore_terminations": True,
        "reward_coef": 1.0, "use_custom_reward": True, "use_rel_reward": True, "center_crop": False, "seed": 0,
        "group_size": 1, "use_fixed_reset_state_ids": True, "max_steps_per_rollout_epoch": 10 ** 6,
        "max_episode_steps": 10 ** 6, "is_eval": True, "assets_path": str(RT_ROOT), "seeds_path": None,
        "video_cfg": {"save_video": False, "info_on_video": False, "video_base_dir": save_dir},
        "enable_offload": False, "camera_near": 0.01,
        "task_config": {
            "task_name": TASK, "step_lim": 10 ** 6, "planner_backend": "mplib", "render_freq": 0, "episode_num": 100,
            "use_seed": False, "save_freq": 15, "embodiment": ["aloha-agilex"], "language_num": 100,
            "domain_randomization": dict(DR_PRESETS[dr]),
            "camera": {"head_camera_type": "D435", "wrist_camera_type": "D435", "collect_head_camera": True,
                       "collect_wrist_camera": True},
            "data_type": {"rgb": True, "third_view": False, "depth": False, "pointcloud": False, "observer": False,
                          "endpose": False, "qpos": True, "mesh_segmentation": False, "actor_segmentation": False},
            "pcd_down_sample_num": 1024, "pcd_crop": True, "save_path": save_dir,
            "clear_cache_freq": int(os.environ.get("RT_CLEAR_CACHE_FREQ", "1")),
            "collect_data": True, "eval_video_log": False,
        },
    })


def build_inner(num_envs, dr="clean"):
    from rlinf.envs.sim.robotwin.robotwin_env import RoboTwinEnv

    env = RoboTwinEnv(inner_cfg(num_envs, dr), num_envs=num_envs, seed_offset=0, total_num_processes=1,
                      worker_info=None, record_metrics=False)
    return env


def install_recorder(task):
    """check_success -> records (any since flag reset, last value) and returns False, so RoboTwin never latches."""
    if getattr(task, "_rt_rec", False):
        return
    orig = type(task).check_success

    def check_success():
        ok = bool(orig(task))
        task._rt_any = task._rt_any or ok
        tr = getattr(task, "_rt_trace", None)
        if tr is not None:  # T064 decision log: every 10th physics step (analysis only, read-only)
            task._rt_tk = getattr(task, "_rt_tk", 0) + 1
            if task._rt_tk % 10 == 1:
                tr.append(trace_row(task, ok))
        return False

    task._rt_orig_cs = lambda: bool(orig(task))
    task._rt_any = False
    task.check_success = check_success
    task._rt_rec = True


def trace_row(task, ok):
    """T064 privileged per-step state: bottle functional point xyz, left/right gripper value, success now."""
    fp = np.asarray(task.bottle.get_functional_point(0), dtype=np.float64).reshape(-1)[:3]
    r = task.robot
    return [float(fp[0]), float(fp[1]), float(fp[2]), float(r.get_left_gripper_val()),
            float(r.get_right_gripper_val()), float(ok)]


def fix_instruction(sub, seed):
    """Deterministic instruction from the episode's own info (RoboTwin 'seen' templates)."""
    from description.utils.generate_episode_instructions import generate_episode_descriptions

    info = sub.task.get_info()
    d = generate_episode_descriptions(TASK, [info], 1, int(seed))
    instr = d[0]["seen"][0]
    sub.instruction = instr
    sub.task.set_instruction(instr)
    return instr


def joint_limits(inner):
    """[14] lo / hi from the URDF (arm joints) and [0, 1] for the grippers."""
    r = inner.venv.envs[0].task.robot
    lo, hi = [], []
    for joints in (r.left_arm_joints, None, r.right_arm_joints, None):
        if joints is None:
            lo.append(0.0), hi.append(1.0)
            continue
        for j in joints:
            lim = np.asarray(j.get_limit()).reshape(-1)
            lo.append(float(lim[0]) if np.isfinite(lim[0]) else -np.pi)
            hi.append(float(lim[1]) if np.isfinite(lim[1]) else np.pi)
    return torch.tensor(lo), torch.tensor(hi)


class RTBatch:
    """Seeded reset / step of a subset of RoboTwin sub-envs, with the success recorder. Shared by the RLinf env
    wrapper and the standalone validation scripts."""

    def __init__(self, num_envs, dr="clean"):
        self.inner = build_inner(num_envs, dr)
        self.venv = self.inner.venv
        self.n = num_envs
        for s in self.venv.envs:
            install_recorder(s.task)
        self.lo = self.hi = None  # joint limits: the robot exists only after the first reset
        self.instr = [None] * num_envs

    def reset(self, idx, seeds):
        idx = [int(i) for i in idx]
        self.venv.reset(env_idx=idx, env_seeds=[int(s) for s in seeds])
        for i, s in zip(idx, seeds):
            sub = self.venv.envs[i]
            install_recorder(sub.task)
            sub.task._rt_any = False
            self.instr[i] = fix_instruction(sub, s)
        if self.lo is None:
            self.lo, self.hi = joint_limits(self.inner)
        return self.obs(idx)

    def obs(self, idx):
        raw = [self.venv.envs[i].get_obs() for i in idx]
        return self.inner._extract_obs_image(raw)

    def step(self, idx, actions):
        """actions [len(idx), E, 14] numpy. Returns (obs of idx, succ_any [len], succ_end [len])."""
        futs = []
        for j, i in enumerate(idx):
            self.venv.envs[i].task._rt_any = False
            futs.append(self.venv.env_thread_pool.submit(self.venv.envs[i].step, actions[j]))
        raws = [f.result(timeout=1200)["obs"] for f in futs]
        any_ = [bool(self.venv.envs[i].task._rt_any) for i in idx]
        end = [self.venv.envs[i].task._rt_orig_cs() for i in idx]
        return self.inner._extract_obs_image(raws), any_, end


def _small(img):
    """T064: uint8 HxWx3 camera image at half resolution (decision-log frames)."""
    x = img.cpu().numpy() if isinstance(img, torch.Tensor) else np.asarray(img)
    return np.ascontiguousarray(x[::2, ::2]).astype(np.uint8)


def obs_select(obs, idx):
    out = {}
    for k, v in obs.items():
        if k == "task_descriptions":
            out[k] = [v[i] for i in idx]
        elif v is None:
            out[k] = None
        else:
            out[k] = v[idx]
    return out


# ---------------------------------------------------------------- RLinf env wrapper
class ResidualRoboTwinEnv:
    """RLinf env interface subset used by EnvWorker: reset / chunk_step / properties (as core.ResidualVLAEnv)."""

    def __init__(self, cfg, num_envs, seed_offset, total_num_processes, worker_info, record_metrics=True):
        setup_env_vars()
        self.cfg = cfg
        vr = cfg.vla_residual
        self.vr = vr
        self.split = str(vr.split)
        self.seed = int(cfg.seed) + seed_offset
        self.auto_reset = bool(cfg.auto_reset)
        self.ignore_terminations = bool(cfg.ignore_terminations)
        self.group_size = int(cfg.get("group_size", 1))
        if int(vr.get("seed_group", 0) or 0) > 0:  # T059: seed group may exceed the env count (RLinf asserts env % group)
            self.group_size = int(vr.seed_group)
        self.video_cfg = cfg.video_cfg
        self.worker_info = worker_info
        self.E = int(vr.exec_len)
        self.max_dec = int(vr.max_decisions)
        assert self.E * self.max_dec == STEP_LIM, (self.E, self.max_dec)
        self.squash = str(vr.get("squash", "tanh"))
        self.alpha_cpu = torch.tensor([float(a) for a in vr.alpha], dtype=torch.float32)
        assert self.alpha_cpu.numel() == ADIM
        key = (num_envs, str(vr.get("dr", "clean")))
        if key not in _INNER:
            _INNER[key] = RTBatch(num_envs, key[1])
            _INNER[key]._vr_owner = None
        self.rt = _INNER[key]
        self.n_interrupted = 0
        self.vla = get_vla()
        self.dev = self.vla.device
        self.alpha = self.alpha_cpu.to(self.dev)
        n_eval = int(vr.get("n_eval", 128))
        self.pool = load_seeds("eval")[:n_eval] if self.split == "eval" else load_seeds("train")
        self.eval_cursor = 0
        self.eval_rep = int(vr.get("eval_noise_rep", 0))
        # T059 resume: a resumed run must not replay the train seed / noise stream of update 0 (eval unaffected)
        self.resume_step = int(os.environ.get("RT_RESUME_STEP", "0"))
        rs = 7919 * self.resume_step if self.split != "eval" else 0
        self.gen = torch.Generator().manual_seed(1000003 * self.seed + (7 if self.split == "eval" else 0) + rs)
        # T059: GRPO group larger than the env count (4 envs, group 8) -> one group spans group_size // B
        # consecutive full resets (= consecutive rollout epochs; RLinf orders the batch epoch-major, so
        # rewards.view(-1, group_size) sees exactly those episodes as one group)
        self._grp_seed, self._grp_left, self._last_draw = None, 0, None
        self.mem_log = os.environ.get("RT_MEM_LOG", "0") == "1"
        B = num_envs
        self.B = B
        self.seeds = torch.zeros(B, dtype=torch.long)
        self.dec = torch.zeros(B, dtype=torch.long, device=self.dev)
        self.success_once = torch.zeros(B, dtype=torch.bool, device=self.dev)
        self.done = torch.zeros(B, dtype=torch.bool, device=self.dev)
        self.returns = torch.zeros(B, device=self.dev)
        self._logged = torch.zeros(B, dtype=torch.bool)
        self.a_base = torch.zeros(B, H, ADIM, device=self.dev)
        self.feat = torch.zeros(B, FEAT_DIM, device=self.dev)
        self.qpos = torch.zeros(B, ADIM, device=self.dev)
        self._is_start = True
        self.log_dir = os.environ.get("VR_LOG_DIR")
        self.eval_count = -1
        self.res_abs = torch.zeros(B, device=self.dev)
        self.clip_frac = torch.zeros(B, device=self.dev)
        self._t0 = time.time()
        # T064: per-decision log (eval split only; VR_DEC_LOG=1) -> $VR_LOG_DIR/declog/s<seed>.npz, analysis only
        self.declog = os.environ.get("VR_DEC_LOG", "0") == "1" and self.split == "eval" and bool(self.log_dir)
        self._ep = [None] * B

    def _log(self, name, rows):
        if not self.log_dir or not rows:
            return
        with open(os.path.join(self.log_dir, name), "a") as f:
            for r in rows:
                r["wall"] = round(time.time(), 1)
                f.write(json.dumps(r) + "\n")

    # --- properties used by RLinf
    @property
    def num_envs(self):
        return self.B

    @property
    def device(self):
        return self.dev

    @property
    def elapsed_steps(self):
        return self.dec.clone()

    @property
    def is_start(self):
        return self._is_start

    @is_start.setter
    def is_start(self, v):
        self._is_start = v

    @property
    def total_num_group_envs(self):
        return len(self.pool)

    def update_reset_state_ids(self):
        pass

    # --- seeds / noise
    def _draw_seeds(self, n):
        if self.split == "eval":
            idx = (torch.arange(n) + self.eval_cursor) % len(self.pool)
            self.eval_cursor = int((self.eval_cursor + n) % len(self.pool))
            return torch.tensor([self.pool[i] for i in idx.tolist()])
        if self.group_size > n:
            assert n == self.B and self.group_size % n == 0, (n, self.B, self.group_size)
            if self._grp_left == 0:
                self._grp_seed = self.pool[int(torch.randint(0, len(self.pool), (1,), generator=self.gen))]
                self._grp_left = self.group_size // n
            self._grp_left -= 1
            return torch.full((n,), int(self._grp_seed), dtype=torch.long)
        ng = max(1, -(-n // self.group_size))
        pick = torch.randint(0, len(self.pool), (ng,), generator=self.gen).tolist()
        return torch.tensor([self.pool[p] for p in pick]).repeat_interleave(self.group_size)[:n]

    def _noise(self, idx):
        if self.split == "eval":
            zs = []
            for i in idx:
                g = torch.Generator().manual_seed(int(self.seeds[i]) * 64 + int(self.dec[i]) + 1_000_003 * self.eval_rep)
                zs.append(torch.randn(*self.vla.noise_shape, generator=g))
            return torch.stack(zs)
        return self.vla.noise(len(idx), self.gen)

    def _make_obs(self, wobs, idx):
        if self.mem_log:
            torch.cuda.reset_peak_memory_stats(self.dev)
        acts, f = self.vla.act(wobs, self._noise(idx))
        if self.mem_log:  # T059 profile: torch peak of one pi0.5 call vs whole-device use (renderers are non-torch)
            free, tot = torch.cuda.mem_get_info(self.dev)
            self._log("mem.jsonl", [dict(split=self.split, n=len(idx), dec=int(self.dec[idx[0]]),
                                         alloc=torch.cuda.memory_allocated(self.dev) >> 20,
                                         peak=torch.cuda.max_memory_allocated(self.dev) >> 20,
                                         reserved=torch.cuda.memory_reserved(self.dev) >> 20,
                                         dev_used=(tot - free) >> 20)])
        di = torch.as_tensor(idx, device=self.dev)
        self.a_base[di] = acts.to(self.dev)
        self.feat[di] = self.vla.standardize(f.to(self.dev))
        self.qpos[di] = wobs["states"].to(self.dev).float()

    def _obs(self):
        ks = (0, self.E // 2, self.E - 1)
        summ = torch.stack([self.a_base[:, k] - self.qpos for k in ks], 1) / SUM_SCALE.to(self.dev)
        st = torch.cat([self.feat, self.qpos, summ.reshape(self.B, -1),
                        (self.dec.float() / self.max_dec)[:, None]], 1)
        return {"states": st.float()}

    # --- gym API
    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        B = self.B
        if "env_idx" in options:
            idx = torch.as_tensor(options["env_idx"]).cpu().flatten().tolist()
        else:
            idx = list(range(B))
            if self.split == "eval":
                self.eval_cursor = 0
                self.eval_count += 1
        if options.pop("_repeat_seeds", False) and self._last_draw is not None:
            s = self._last_draw  # interrupted episodes restart on the same seeds (keeps GRPO group alignment)
        else:
            s = self._draw_seeds(len(idx))
        self._last_draw = s.clone()
        self.seeds[idx] = s
        wobs = self.rt.reset(idx, s.tolist())
        if len(idx) == B:
            self.rt._vr_owner = id(self)
        di = torch.as_tensor(idx, device=self.dev)
        self.success_once[di] = False
        self.done[di] = False
        self.returns[di] = 0
        self.dec[di] = 0
        self.res_abs[di] = 0
        self.clip_frac[di] = 0
        self._logged[idx] = False
        self._make_obs(wobs, idx)
        if self.declog:
            for j, i in enumerate(idx):
                t = self.rt.venv.envs[i].task
                self._ep[i] = dict(seed=int(self.seeds[i]), qpose_tag=int(t.qpose_tag), model_id=int(t.model_id),
                                   instr=str(self.rt.instr[i]), frames=[_small(wobs["main_images"][j])],
                                   start=[trace_row(t, False)], u=[], a_base=[], a=[], qpos=[], trace=[], s_any=[],
                                   s_end=[])
        self._obs_cache = self._obs()
        return {k: v.clone() for k, v in self._obs_cache.items()}, {}

    def chunk_step(self, chunk_actions):
        chunk_actions = torch.as_tensor(chunk_actions)
        if self.rt._vr_owner != id(self):
            return self._interrupted()
        u = chunk_actions[:, 0] if chunk_actions.dim() == 3 else chunk_actions
        u = u.to(self.dev).float()[:, :ADIM]
        sq = torch.tanh(u) if self.squash == "tanh" else u.clamp(-1, 1)
        delta = self.alpha * sq
        B, E = self.B, self.E
        raw = self.a_base[:, :E] + delta[:, None]
        # limits widened to include the base action: the clip only ever bounds the residual (u = 0 -> exact base)
        base = self.a_base[:, :E]
        lo = torch.minimum(self.rt.lo.to(self.dev), base)
        hi = torch.maximum(self.rt.hi.to(self.dev), base)
        a = torch.maximum(torch.minimum(raw, hi), lo)
        # train: finished (terminated) slots are not simulated (their outputs are loss-masked by RLinf)
        act = (~self.done).nonzero().flatten().tolist() if not self.ignore_terminations else list(range(B))
        succ_any = torch.zeros(B, dtype=torch.bool, device=self.dev)
        succ_end = torch.zeros(B, dtype=torch.bool, device=self.dev)
        if act and self.declog:
            for i in act:
                t = self.rt.venv.envs[i].task
                t._rt_trace, t._rt_tk = [], 0
                ep = self._ep[i]
                ep["u"].append(u[i].cpu().numpy()); ep["a_base"].append(base[i].cpu().numpy())
                ep["a"].append(a[i].cpu().numpy()); ep["qpos"].append(self.qpos[i].cpu().numpy())
        if act:
            wobs, any_, end = self.rt.step(act, a[act].cpu().numpy().astype(np.float64))
            if self.declog:
                for j, i in enumerate(act):
                    t = self.rt.venv.envs[i].task
                    ep = self._ep[i]
                    ep["trace"].append(np.asarray(t._rt_trace + [trace_row(t, bool(end[j]))], dtype=np.float32))
                    t._rt_trace = None
                    ep["frames"].append(_small(wobs["main_images"][j]))
                    ep["s_any"].append(bool(any_[j])); ep["s_end"].append(bool(end[j]))
            ai = torch.as_tensor(act, device=self.dev)
            succ_any[ai] = torch.tensor(any_, device=self.dev)
            succ_end[ai] = torch.tensor(end, device=self.dev)
            self.res_abs[ai] += sq[ai].abs().mean(1)
            self.clip_frac[ai] += (raw[ai] != a[ai]).float().mean((1, 2))
        self.dec += 1
        newly = succ_any & ~self.success_once & ~self.done
        reward = newly.float()
        self.success_once |= succ_any
        self.returns += reward
        term = torch.zeros(B, dtype=torch.bool, device=self.dev) if self.ignore_terminations else newly.clone()
        trunc = (self.dec >= self.max_dec) & ~term & ~self.done
        dones = term | trunc
        if act:
            # pi0.5 on the post-step obs of slots that continue (done slots keep their last obs)
            cont = [j for j, i in enumerate(act) if not bool(dones[i])]
            if cont:
                self._make_obs(obs_select(wobs, cont), [act[j] for j in cont])
        self.done |= dones
        infos = {"success": succ_end, "episode": {
            "success_once": self.success_once.clone(), "success_at_end": succ_end.clone(),
            "return": self.returns.clone(), "episode_len": (self.dec * E).clone(),
            "reward": self.returns / (self.dec * E).clamp(min=1)}}
        fin = torch.nonzero(dones).flatten().tolist()
        rows = [dict(split=self.split, eval=self.eval_count, resume_step=self.resume_step,
                     seed=int(self.seeds[i]), dec=int(self.dec[i]),
                     success_once=bool(self.success_once[i]), success_at_end=bool(succ_end[i]),
                     res_abs=round(float(self.res_abs[i] / max(int(self.dec[i]), 1)), 5),
                     clip=round(float(self.clip_frac[i] / max(int(self.dec[i]), 1)), 5))
                for i in fin if not self._logged[i]]
        self._log("eval_episodes.jsonl" if self.split == "eval" else "train_episodes.jsonl", rows)
        for i in fin:
            if self.declog and not self._logged[i] and self._ep[i] is not None:
                self._dump_ep(i)
            self._logged[i] = True
        obs = self._obs()
        if dones.any() and self.auto_reset:
            final_obs = {k: v.clone() for k, v in obs.items()}
            final_info = {"success": succ_end.clone(), "episode": {k: v.clone() for k, v in infos["episode"].items()}}
            idx = torch.nonzero(dones).flatten().cpu()
            obs, _ = self.reset(options={"env_idx": idx})
            infos = dict(infos)
            infos["final_observation"] = final_obs
            infos["final_info"] = final_info
            infos["_final_info"] = dones
            infos["_final_observation"] = dones
            infos["_elapsed_steps"] = dones
        self._obs_cache = {k: v.clone() for k, v in obs.items()}
        return [obs], reward[:, None], term[:, None], trunc[:, None], [infos]

    def _dump_ep(self, i):
        ep, self._ep[i] = self._ep[i], None
        d = os.path.join(self.log_dir, "declog")
        os.makedirs(d, exist_ok=True)
        L = max(len(x) for x in ep["trace"])
        tr = np.full((len(ep["trace"]), L, 6), np.nan, np.float32)
        for k, x in enumerate(ep["trace"]):
            tr[k, :len(x)] = x
        np.savez_compressed(os.path.join(d, f"s{ep['seed']}.npz"), seed=ep["seed"], qpose_tag=ep["qpose_tag"],
                            model_id=ep["model_id"], instr=ep["instr"], frames=np.stack(ep["frames"]),
                            start=np.asarray(ep["start"], np.float32), u=np.stack(ep["u"]),
                            a_base=np.stack(ep["a_base"]), a=np.stack(ep["a"]), qpos=np.stack(ep["qpos"]),
                            trace=tr, s_any=np.asarray(ep["s_any"]), s_end=np.asarray(ep["s_end"]),
                            alpha=self.alpha_cpu.numpy(), lo=self.rt.lo.numpy(), hi=self.rt.hi.numpy())

    def _interrupted(self):
        """The shared scenes were used by the other wrapper since our last step: truncate all in-flight episodes."""
        B = self.B
        self.n_interrupted += 1
        last = self._obs_cache
        trunc = torch.ones(B, dtype=torch.bool, device=self.dev)
        term = torch.zeros(B, dtype=torch.bool, device=self.dev)
        self._log("train_interrupted.jsonl", [dict(n=self.n_interrupted, dec=self.dec.tolist())])
        self._logged[:] = True
        infos = {"success": torch.zeros(B, dtype=torch.bool, device=self.dev), "episode": {
            "success_once": self.success_once.clone(), "success_at_end": torch.zeros(B, dtype=torch.bool, device=self.dev),
            "return": self.returns.clone(), "episode_len": (self.dec * self.E).clone(),
            "reward": self.returns / (self.dec * self.E).clamp(min=1)}}
        obs, _ = self.reset(options={"_repeat_seeds": True})
        if self.auto_reset:
            infos["final_observation"] = last
            infos["final_info"] = {"success": infos["success"].clone(), "episode": dict(infos["episode"])}
            infos["_final_info"] = trunc
            infos["_final_observation"] = trunc
            infos["_elapsed_steps"] = trunc
        return [obs], torch.zeros(B, 1, device=self.dev), term[:, None], trunc[:, None], [infos]

    def step(self, actions=None, auto_reset=True):
        actions = torch.as_tensor(actions)
        o, r, te, tr, inf = self.chunk_step(actions[:, None] if actions.dim() == 2 else actions)
        return o[0], r[:, 0], te[:, 0], tr[:, 0], inf[0]

    def render(self, info, rew=None):
        return None

    def offload(self):
        pass

    def onload(self):
        pass
