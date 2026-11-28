"""T040 chunk critic re-trained on CPU (prereg sec. 0): qvgm.critic.train unchanged, branch MC = reconstructed
T026/T031 rows only; predictions (Q, grad) on every branch row incl. T017 test rows.

  python -m wmgate.t040repro --fold 0 --seed 0 [--threads 16]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from qvgm import critic as QC

ROOT = Path("/workspace/stochrl_t043")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    D = dict(np.load(ROOT / "t040repro_data.npz"))
    tr = D["br_train"]
    Dt = dict(D)
    for k in ("br_src", "br_sid", "br_eid", "br_dec", "br_fold", "br_is_base", "br_A", "br_z", "br_G"):
        Dt[k] = D[k][tr]
    models, info = QC.train(Dt, a.fold, a.seed, steps=a.steps, dev="cpu", log=True)
    pr = QC.predict(models, D, dev="cpu")
    od = ROOT / "t040repro"; od.mkdir(exist_ok=True)
    np.savez_compressed(od / f"oof_{a.fold}_s{a.seed}.npz", **pr)
    print(json.dumps(dict(fold=a.fold, seed=a.seed, n_buf=info["n_buf"], n_br=info["n_br"], wall_s=info["wall_s"])))


if __name__ == "__main__":
    main()
