"""T047: OOD env compatibility probe (build, reset with fixed ids, one zero-delta step; obs keys / shapes / control)."""
import json, sys, time
import torch
from repcritic import rc_common as C

env_id, obj_set = sys.argv[1], sys.argv[2]
from rlinf.envs.sim.maniskill.maniskill_env import ManiskillEnv
cfg = C.env_cfg(4, obj_set=obj_set); cfg.init_params.id = env_id
t0 = time.time()
env = ManiskillEnv(cfg, num_envs=4, seed_offset=0, total_num_processes=1, worker_info=None, record_metrics=True)
u = env.env.unwrapped
obs, _ = env.reset(seed=0, options={"episode_id": torch.tensor([0, 1, 2, 3], device=env.device)})
a = torch.zeros(4, 7, device=env.device); a[:, 6] = 1.0
obs2, r, te, tr, inf = env.step(a)
ref = dict(main_images=(4, 480, 640, 3))
out = dict(env=env_id, obj_set=obj_set, total=int(u.total_num_trials), control=str(u.control_mode),
           obs={k: list(v.shape) if hasattr(v, "shape") else type(v).__name__ for k, v in obs2.items()},
           instr=list(env.instruction)[:4], act_lo=env.env.action_space.low[0].tolist(),
           act_hi=env.env.action_space.high[0].tolist(), build_s=round(time.time() - t0, 1),
           mem_gb=round(torch.cuda.mem_get_info()[1] / 1e9 - torch.cuda.mem_get_info()[0] / 1e9, 1))
print("PROBE " + json.dumps(out), flush=True)
