"""T061: from the base run's stats npz (t058_base.py --mode direct): feature standardization stats and alpha.

alpha (T058 rule): 0.1 x q90 of the within-chunk joint range (max - min over the 25 executed actions of one chunk),
per joint index, the larger of the two arms (same value for both arms); gripper 0.5 (half the 0..1 range).
feature stats: per-dim mean / std of the raw OFT last-layer head-image feature over all base decisions
(std floored at 1e-3 x median std).
usage: python t061_stats.py <stats npz> <task>  -> vla_residual/feat_stats_oft_<task>.npz, configs/t061_alpha_<task>.txt
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
src, task = sys.argv[1], sys.argv[2]
d = np.load(src)
feat, chunk, qpos = d["feat"], d["chunk"], d["qpos"]  # [N, 4096], [N, 25, 14], [N, 14]
rng = chunk.max(1) - chunk.min(1)  # [N, 14]
q90 = np.quantile(rng, 0.9, axis=0)
arm = np.maximum(q90[0:6], q90[7:13])
alpha = [round(float(x), 3) for x in 0.1 * arm] + [0.5]
alpha = alpha + alpha
mu = feat.mean(0)
sd = feat.std(0)
sd = np.maximum(sd, 1e-3 * np.median(sd))
np.savez(HERE / f"feat_stats_oft_{task}.npz", mean=mu.astype(np.float32), std=sd.astype(np.float32))
(HERE / "configs" / f"t061_alpha_{task}.txt").write_text("[" + ",".join(f"{a:g}" for a in alpha) + "]\n")
grip = chunk[..., [6, 13]]
info = dict(task=task, n_chunks=int(len(chunk)), q90_range_per_dim=np.round(q90, 4).tolist(),
            q50_range_per_dim=np.round(np.quantile(rng, 0.5, axis=0), 4).tolist(), alpha=alpha,
            gripper_min=float(grip.min()), gripper_max=float(grip.max()),
            gripper_out_of_01_frac=float(((grip < 0) | (grip > 1)).mean()),
            first_action_minus_qpos_absmean=np.round(np.abs(chunk[:, 0] - qpos).mean(0), 4).tolist(),
            feat_norm_mean=float(np.linalg.norm(feat, axis=1).mean()), feat_sd_median=float(np.median(sd)))
json.dump(info, open(Path(src).with_name(f"alpha_info_{task}.json"), "w"), indent=1)
print(json.dumps(info))
