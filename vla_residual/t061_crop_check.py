"""T061: rt_oft.center_crop_np vs RLinf's TF center_crop_image (tensorflow-cpu 2.15 from an isolated --target dir).
usage: PYTHONPATH=/workspace/data0/t061/pylib_tf:<RLinf>:<worktree> python -I-less t061_crop_check.py [images.npz]
Random images + (if given) real RoboTwin head frames ("main_images_raw" [N, H, W, 3] uint8).
"""
import json
import sys

import numpy as np

from rlinf.envs.utils import center_crop_image
from vla_residual.rt_oft import center_crop_np

rng = np.random.default_rng(0)
imgs = [rng.integers(0, 256, (240, 320, 3), dtype=np.uint8) for _ in range(8)]
imgs += [rng.integers(0, 256, (480, 640, 3), dtype=np.uint8) for _ in range(2)]
if len(sys.argv) > 1:
    imgs += list(np.load(sys.argv[1])["main_images_raw"])
res = []
for im in imgs:
    a = np.asarray(center_crop_image(im)).astype(np.int16)
    b = np.asarray(center_crop_np(im)).astype(np.int16)
    d = np.abs(a - b)
    res.append(dict(shape=list(im.shape), out=list(a.shape), max_diff=int(d.max()), frac_diff=float((d > 0).mean())))
summ = dict(n=len(res), max_diff=max(r["max_diff"] for r in res), mean_frac_diff=float(np.mean([r["frac_diff"] for r in res])),
            per_image=res)
print("[t061] CROP_CHECK", json.dumps(summ))
