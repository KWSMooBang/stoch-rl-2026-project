"""T045 pre-training validation (single process, no Ray, physical GPU 0).

  crn   : train split, 32 envs = 4 groups of 8, train_crn=True. Two full resets (= two rollout epochs), 4 decisions
          each with random residuals. Checks: pi0.5 noise bitwise identical within a group at every decision,
          different between groups / decisions / rollouts; decision-0 base chunk bitwise identical within a group
          (same obs + same noise) and different between groups; rollout log (log_rollouts) written and consistent.
  dump  : (run once with the E2 code 0b2d9ca on PYTHONPATH and once with this branch, train_crn=False) train split,
          seed 0, 2 full resets x 4 decisions, u = fixed pseudo-random sequence; saves eids, noise and base chunks.
  cmp   : compare two dumps bitwise (eids, noise, decision-0 chunks; later decisions reported as fraction equal).
usage: vla_residual/t045_py.sh vla_residual.validate_t045 --test crn --out /outputs/StochRL/t045/val
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from vla_residual import core as V
from vla_residual.validate import make_cfg

B, G, NDEC = 32, 8, 4


def make_env(crn, log=False, seed=0):
    extra = dict(train_crn=True) if crn else {}
    if log:
        extra["log_rollouts"] = True
    cfg = make_cfg("train", group_size=G, auto_reset=False, ignore_term=False, **extra)
    cfg.seed = seed
    return V.ResidualVLAEnv(cfg, B, 0, 1, None)


def record(env, n_resets=2, ndec=NDEC):
    """Capture the pi0.5 noise of every _noise call, the base chunk after it, and eids."""
    rec = []
    orig = env._noise

    def wrap(idx):
        z = orig(idx)
        rec.append(dict(idx=idx.clone(), z=z.detach().cpu().clone(), dec=env.dec.cpu().clone(),
                        rollout=getattr(env, "train_rollout", None)))
        return z

    env._noise = wrap
    ug = torch.Generator().manual_seed(123)
    out = []
    for r in range(n_resets):
        env.reset()
        steps = [dict(eids=env.eids.clone(), a_base=env.a_base.cpu().clone(), noise=rec[-1]["z"])]
        for d in range(ndec):
            u = 0.3 * torch.randn(B, 1, V.ACT_DIM, generator=ug)
            env.chunk_step(u.to(env.device))
            steps.append(dict(eids=env.eids.clone(), a_base=env.a_base.cpu().clone(), noise=rec[-1]["z"]))
        out.append(steps)
    env._noise = orig
    return out


def test_crn(outdir):
    logdir = tempfile.mkdtemp(prefix="t045_val_")
    os.environ["VR_LOG_DIR"] = logdir
    env = make_env(True, log=True)
    env.log_dir = logdir
    ng = B // G
    res = dict(per_decision=[])
    out = record(env, n_resets=2, ndec=V.T_DEC)  # full 16 decisions so the rollout log is dumped
    ok_within, ok_between, chunk0_within, chunk0_between = True, True, True, True
    noises = []
    for r, steps in enumerate(out):
        for d, st in enumerate(steps[:V.T_DEC]):
            z = st["noise"]
            w = all(bool((z[g * G:(g + 1) * G] == z[g * G]).all()) for g in range(ng))
            bt = all(not torch.equal(z[g * G], z[h * G]) for g in range(ng) for h in range(g + 1, ng))
            ok_within &= w
            ok_between &= bt
            noises.append(z[::G])
            if d == 0:
                a = st["a_base"]
                cw = [bool((a[g * G:(g + 1) * G] == a[g * G]).all()) for g in range(ng)]
                cmax = [float((a[g * G:(g + 1) * G] - a[g * G]).abs().max()) for g in range(ng)]
                cb = all(not torch.equal(a[g * G], a[h * G]) for g in range(ng) for h in range(g + 1, ng))
                chunk0_within &= all(cw)
                chunk0_between &= cb
                res[f"rollout{r}_chunk0_group_identical"] = cw
                res[f"rollout{r}_chunk0_group_maxdiff"] = cmax
                res[f"rollout{r}_eids_groups"] = st["eids"][::G].tolist()
                res[f"rollout{r}_same_eid_in_group"] = all(bool((st["eids"][g * G:(g + 1) * G] == st["eids"][g * G]).all())
                                                           for g in range(ng))
    allz = torch.cat(noises)
    flat = allz.reshape(allz.shape[0], -1)
    uniq = len({tuple(x[:8].tolist()) for x in flat})
    res.update(noise_identical_within_group=ok_within, noise_distinct_between_groups=ok_between,
               noise_unique_group_decision_rollout=f"{uniq}/{len(flat)}",
               chunk0_identical_within_group=chunk0_within, chunk0_distinct_between_groups=chunk0_between,
               train_rollout_counter=env.train_rollout)
    # later decisions: obs diverge (different residuals) but noise is still shared
    later = [float((s["a_base"][0:G] - s["a_base"][0]).abs().max()) for s in out[0][1:]]
    res["group0_chunk_maxdiff_dec1_16"] = later
    files = sorted(Path(logdir, "rollouts").glob("r*.npz"))
    res["rollout_log_files"] = [f.name for f in files]
    if files:
        z = np.load(files[0])
        res["rollout_log_shapes"] = {k: list(z[k].shape) for k in ("states", "u", "eids", "done_dec", "once")}
        res["rollout_log_done_dec_ok"] = bool((z["done_dec"] >= 1).all() and (z["done_dec"] <= 16).all())
        res["rollout_log_eids_match"] = z["eids"].tolist() == out[0][0]["eids"].tolist()
    res["pass"] = bool(ok_within and ok_between and res["noise_unique_group_decision_rollout"].split("/")[0]
                       == str(len(flat)) and res["rollout0_same_eid_in_group"] and len(files) == 2)
    (Path(outdir) / "crn.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def test_dump(path):
    env = make_env(False)
    out = record(env, n_resets=2, ndec=NDEC)
    torch.save(out, path)
    print(f"[dump] saved {path}; eids {out[0][0]['eids'][::G].tolist()}")


def test_cmp(a, b, outdir, name):
    A, Bd = torch.load(a), torch.load(b)
    res = dict(a=a, b=b)
    for r in range(len(A)):
        res[f"r{r}_eids_equal"] = all(torch.equal(x["eids"], y["eids"]) for x, y in zip(A[r], Bd[r]))
        res[f"r{r}_noise_equal_per_decision"] = [torch.equal(x["noise"], y["noise"]) for x, y in zip(A[r], Bd[r])]
        res[f"r{r}_chunk_equal_frac_per_decision"] = [
            float((x["a_base"] == y["a_base"]).reshape(B, -1).all(1).float().mean()) for x, y in zip(A[r], Bd[r])]
    res["pass"] = bool(all(res[f"r{r}_eids_equal"] and all(res[f"r{r}_noise_equal_per_decision"])
                           and res[f"r{r}_chunk_equal_frac_per_decision"][0] == 1.0 for r in range(len(A))))
    (Path(outdir) / f"{name}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True, choices=["crn", "dump", "cmp"])
    ap.add_argument("--out", default="/outputs/StochRL/t045/val")
    ap.add_argument("--path")
    ap.add_argument("--a")
    ap.add_argument("--b")
    ap.add_argument("--name", default="e2_equiv")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.test == "crn":
        test_crn(a.out)
    elif a.test == "dump":
        test_dump(a.path)
    else:
        test_cmp(a.a, a.b, a.out, a.name)


if __name__ == "__main__":
    main()
