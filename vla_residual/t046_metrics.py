"""T046: add the log-std trajectory to $RUN_DIR/metrics.json["t046"] (CPU, after training; t045_metrics runs first
and writes metrics.json["t045"]: per-update train success, zero-advantage group fraction, nsr8).

logstd.jsonl (rlinf_ext._log_logstd, rollout policy, one line per weight version: version 0 = initial, version k =
after update k) is cross-checked against the saved actor checkpoints (global_step_9/18/27).
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    a = ap.parse_args()
    rd = Path(a.run_dir)
    traj = [json.loads(l) for l in open(rd / "logstd.jsonl")] if (rd / "logstd.jsonl").exists() else []
    ck = {}
    for f in sorted(glob.glob(f"{rd}/rlinf_logs/*/checkpoints/global_step_*/actor/model_state_dict/full_weights.pt")):
        s = int(re.search(r"global_step_(\d+)", f).group(1))
        ck[s] = [round(float(x), 6) for x in torch.load(f, map_location="cpu")["actor_logstd"].reshape(-1)]
    out = dict(logstd_per_version=[t["logstd"] for t in traj], logstd_ckpt=ck,
               arm_mean=[sum(t["logstd"][:6]) / 6 for t in traj], grip=[t["logstd"][6] for t in traj],
               note="version 0 = initial weights, version k = rollout weights after update k (logged on change)")
    m = json.loads((rd / "metrics.json").read_text()) if (rd / "metrics.json").exists() else {}
    m["t046"] = out
    (rd / "metrics.json").write_text(json.dumps(m, indent=1))
    print(f"[t046_metrics] versions {len(traj)} ckpts {sorted(ck)}")


if __name__ == "__main__":
    main()
