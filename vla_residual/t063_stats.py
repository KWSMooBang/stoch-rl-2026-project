"""T063: alpha (0.1 x q90 rule, T058) and VLM feature standardization stats from t058_base.py direct-mode stats npz.
alpha_j = 0.1 * max(q90 over chunks of left-arm joint j within-chunk range, same for right arm j); gripper 0.5.
feat stats = mean / std over all (episode, decision) raw head-image features (train seeds, DR rand).
usage: python t063_stats.py alpha <stats_clean.npz> | feat <stats_rand_train.npz> <out.npz>
"""
import json
import sys

import numpy as np

if sys.argv[1] == "alpha":
    c = np.load(sys.argv[2])["chunk"]  # [N, E, 14]
    rng = c.max(1) - c.min(1)
    q = np.quantile(rng, 0.9, axis=0)
    arm = np.maximum(q[0:6], q[7:13])
    a = [round(float(x), 2) for x in 0.1 * arm]
    alpha = a + [0.5] + a + [0.5]
    print(json.dumps(dict(n=int(c.shape[0]), q90=[round(float(x), 4) for x in q], alpha=alpha)))
else:
    f = np.load(sys.argv[2])["feat"].astype(np.float64)
    np.savez(sys.argv[3], mean=f.mean(0).astype(np.float32), std=(f.std(0) + 1e-6).astype(np.float32), n=f.shape[0])
    print("feat n", f.shape)
