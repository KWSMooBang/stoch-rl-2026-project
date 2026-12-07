"""T067 smoke check (1 update): group composition and GRPO advantages.

For the smoke run (group size G):
  - train_episodes.jsonl first 64 rows: G consecutive rows (= G/4 rollout epochs, or 4/G of one epoch) share one
    initial state; 64/G distinct groups.
  - grpo_groups.jsonl call 1: group_size = G, 64/G groups; per-group score multiset == the success_once multiset of the
    episodes of that group; adv0 == (score - group mean) / (group std (unbiased) + 1e-6) recomputed from the scores.
With --ref <t059 run dir> (G = 8 only): the first 64 train seeds equal the reference run's first 64 (same seed -> same
group composition up to the first group whose outcomes differ: the residual exploration noise is unseeded,
see t067_seed_replay.py), and per-group outcome agreement is reported (PhysX / pi0.5 run-to-run nondeterminism ~2%).
usage: python vla_residual/t067_smoke_check.py --run_dir <smoke run dir> --group_size G [--ref <dir>]
"""
import argparse
import json
from pathlib import Path

import numpy as np


def rows(p):
    p = Path(p)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--group_size", type=int, required=True)
    ap.add_argument("--ref", default=None)
    a = ap.parse_args()
    g = a.group_size
    tr = [r for r in rows(Path(a.run_dir) / "train_episodes.jsonl") if r.get("resume_step", 0) == 0][:64]
    gl = rows(Path(a.run_dir) / "grpo_groups.jsonl")
    res = dict(run=Path(a.run_dir).name, group_size=g, n_train_rows=len(tr), n_grpo_rows=len(gl))
    assert len(tr) == 64, f"expected 64 train rows for update 1, found {len(tr)}"
    assert gl, "grpo_groups.jsonl missing (VR_GRPO_LOG not active in the actor?)"
    grp = [tr[j:j + g] for j in range(0, 64, g)]
    res["groups_seed_consistent"] = all(len({x["seed"] for x in q}) == 1 for q in grp)
    res["group_seeds"] = [q[0]["seed"] for q in grp]
    r1 = gl[0]
    sc = np.array(r1["scores"], float)
    res["grpo_group_size"] = r1["group_size"]
    res["grpo_n_groups"] = r1["n_groups"]
    res["frac_signal_actor"] = r1["frac_signal"]
    res["frac_signal_episodes"] = float(np.mean([len({x["success_once"] for x in q}) > 1 for q in grp]))
    res["score_multiset_match"] = all(
        sorted(sc[i].tolist()) == sorted(float(x["success_once"]) for x in q) for i, q in enumerate(grp))
    mu, sd = sc.mean(1, keepdims=True), sc.std(1, ddof=1, keepdims=True)
    adv = ((sc - mu) / (sd + 1e-6)).flatten()
    a0 = np.array(r1["adv0"], float)
    res["adv0_len"] = len(a0)
    res["adv0_max_abs_err"] = float(np.abs(a0 - adv).max())
    res["adv_group_mean_max_abs"] = float(np.abs(a0.reshape(-1, g).mean(1)).max())
    ok = (res["groups_seed_consistent"] and r1["group_size"] == g and r1["n_groups"] == 64 // g
          and res["score_multiset_match"] and res["adv0_max_abs_err"] < 1e-4 and len(a0) == 64
          and abs(res["frac_signal_actor"] - res["frac_signal_episodes"]) < 1e-9)
    if a.ref:
        rt = [r for r in rows(Path(a.ref) / "train_episodes.jsonl") if r.get("resume_step", 0) == 0][:64]
        res["ref"] = str(a.ref)
        res["ref_seeds_equal"] = [r["seed"] for r in rt] == [r["seed"] for r in tr]
        rg = [rt[j:j + g] for j in range(0, 64, g)]
        res["ref_group_success_equal"] = int(sum(
            sorted(x["success_once"] for x in q) == sorted(x["success_once"] for x in p) for q, p in zip(grp, rg)))
        res["ref_success_rate"] = float(np.mean([r["success_once"] for r in rt]))
        res["ref_frac_signal"] = float(np.mean([len({x["success_once"] for x in q}) > 1 for q in rg]))
        res["ref_first_group_seed_equal"] = rt[0]["seed"] == tr[0]["seed"]
        ok = ok and res["ref_first_group_seed_equal"]   # later groups depend on outcomes: see t067_seed_replay.py
    res["train_success_rate"] = float(np.mean([r["success_once"] for r in tr]))
    res["PASS"] = bool(ok)
    print(json.dumps(res, indent=1))
    out = Path(a.run_dir) / "t067_smoke_check.json"
    try:
        out.write_text(json.dumps(res, indent=1))
    except OSError:
        pass


if __name__ == "__main__":
    main()
