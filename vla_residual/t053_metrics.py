"""T053: privileged-input diagnostics -> $RUN_DIR/metrics.json["t053"] (CPU, after training).

Input blocks of the actor's first linear (weight [256, 2100]): VLA 2048 | qpos 8 | base chunk 35 | t 1 | oracle 8.
  wnorm (training trajectory): $RUN_DIR/wnorm.jsonl rows written by the rlinf_ext forward pre-hook whenever the
        first-layer weight changed in a process (rollout worker: once per synced update, row 0 = init). For each
        process: Frobenius norm per block ("fro") and per-column RMS norm ("per_col" = fro / sqrt(#cols), comparable
        across blocks of different width); "delta_fro" = ||W_k - W_0|| per block is not recoverable from norms, so
        the checkpoints give it instead.
  ckpt: every checkpoints/global_step_N actor state dict -> per block fro, per_col, and ||W_N - W_init|| per block
        (W_init rebuilt with the same seed is not available offline; the global_step_0-equivalent is wnorm row 0, so
        drift is reported vs the first saved checkpoint and as fro change vs wnorm row 0).
        The hook also saves the rollout worker's init weight (wnorm_init_w_<pid>.npy), so drift_per_col =
        ||W_N - W_init||_block / sqrt(#cols) per checkpoint (drift_vs = "init"); drift_oracle_over_vla_per_col > 1 means
        updates move the oracle columns more than the VLA columns per input dim.
  Usage ratio: oracle per-col norm / VLA per-col norm (at init ~1 for orthogonal init; growth = the update concentrates
        on the oracle columns).
Per update (64 train episodes = 8 GRPO groups of 8): train_once, zero_adv_frac_sparse (all-equal success in a group),
  dec_to_success. Held-out evaluations (eval_episodes.jsonl, dist_log): once / end / failure pT (t052_metrics.heldout).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from vla_residual.t048_metrics import GS, PER_UPDATE, jl, mean, summ
from vla_residual.t052_metrics import heldout

BLOCKS = [2048, 8, 35, 1, 8]
NAMES = ["vla", "qpos", "base_chunk", "t", "oracle"]


def per_update(eps):
    rows = []
    for k in range(len(eps) // PER_UPDATE):
        blk = eps[k * PER_UPDATE:(k + 1) * PER_UPDATE]
        groups = {}
        for e in blk:
            groups.setdefault(e["eid"], []).append(e)
        full = [g for g in groups.values() if len(g) == GS]
        rows.append(dict(update=k + 1, train_once=mean([e["success_once"] for e in blk]),
                         dec_to_success=mean([e["dec"] for e in blk if e["success_once"]]),
                         zero_adv_frac_sparse=mean([len({e["success_once"] for e in g}) == 1 for g in full]) if full else None,
                         n_groups=len(full)))
    return rows


def named(v):
    return dict(zip(NAMES, v))


def wnorm_traj(rd):
    rows = jl(rd / "wnorm.jsonl")
    by = {}
    for r in rows:
        by.setdefault(r["pid"], []).append(r)
    procs = []
    for pid, rs in by.items():
        rs.sort(key=lambda r: r["n"])
        procs.append(dict(pid=pid, n_rows=len(rs), grad_rows=sum(r["grad"] for r in rs),
                          traj=[dict(n=r["n"], t=r["t"], grad=r["grad"], fro=named(r["fro"]), per_col=named(r["per_col"]),
                                     oracle_over_vla_per_col=r["per_col"][4] / r["per_col"][0]) for r in rs]))
    # primary = the no-grad (rollout inference) process with the most rows
    nog = [p for p in procs if p["grad_rows"] == 0] or procs
    prim = max(nog, key=lambda p: p["n_rows"]) if nog else None
    return dict(processes=[{k: v for k, v in p.items() if k != "traj"} for p in procs],
                primary_pid=prim["pid"] if prim else None, primary=prim["traj"] if prim else [])


def blocks_of(w):
    out, c = [], 0
    for b in BLOCKS:
        out.append(w[:, c:c + b])
        c += b
    return out


def ckpt_norms(rd):
    import torch

    cks = sorted(rd.glob("rlinf_logs/*/checkpoints/global_step_*"), key=lambda p: int(p.name.split("_")[-1]))
    out, w0 = [], None
    inits = sorted(rd.glob("wnorm_init_w_*.npy"))
    if inits:  # the rollout worker's weight before the first update (= the actor's init, synced)
        w0 = torch.as_tensor(np.load(inits[0])).float()
        bl = blocks_of(w0)
        out.append(dict(ckpt="init", step=0, found=True, fro=named([float(b.norm()) for b in bl]),
                        per_col=named([float(b.norm()) / math.sqrt(b.shape[1]) for b in bl])))
    for ck in cks:
        w = None
        for f in sorted(ck.rglob("*.pt")) + sorted(ck.rglob("*.bin")) + sorted(ck.rglob("*.safetensors")):
            try:
                if f.suffix == ".safetensors":
                    from safetensors.torch import load_file
                    sd = load_file(str(f))
                else:
                    sd = torch.load(str(f), map_location="cpu", weights_only=False)
            except Exception:
                continue
            if isinstance(sd, dict):
                for k, v in sd.items():
                    if torch.is_tensor(v) and v.dim() == 2 and v.shape[1] == sum(BLOCKS) and "backbone.0" in k:
                        w = v.float()
                        break
            if w is not None:
                break
        if w is None:
            out.append(dict(ckpt=ck.name, found=False))
            continue
        bl = blocks_of(w)
        r = dict(ckpt=ck.name, step=int(ck.name.split("_")[-1]), found=True,
                 fro=named([float(b.norm()) for b in bl]),
                 per_col=named([float(b.norm()) / math.sqrt(b.shape[1]) for b in bl]))
        if w0 is None:
            w0 = w
        else:
            d = blocks_of(w - w0)
            r["drift_per_col"] = named([float(b.norm()) / math.sqrt(b.shape[1]) for b in d])
            r["drift_vs"] = "init" if inits else "first_ckpt"
            r["drift_oracle_over_vla_per_col"] = r["drift_per_col"]["oracle"] / max(r["drift_per_col"]["vla"], 1e-12)
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    a = ap.parse_args()
    rd = Path(a.run_dir)
    pu = per_update(jl(rd / "train_episodes.jsonl"))
    wn = wnorm_traj(rd)
    tr = wn["primary"]
    if tr:
        f0 = tr[0]["per_col"]
        for r in tr:
            r["per_col_change_vs_init"] = {k: r["per_col"][k] - f0[k] for k in NAMES}
            r["rel_fro_change_vs_init"] = {k: r["fro"][k] / tr[0]["fro"][k] - 1 for k in NAMES}
    try:
        ck = ckpt_norms(rd)
    except Exception as e:  # pragma: no cover
        ck = dict(error=repr(e))
    t053 = dict(blocks=named(BLOCKS), per_update=pu,
                summary={k: summ(pu, k) for k in ("train_once", "zero_adv_frac_sparse", "dec_to_success")},
                wnorm=wn, wnorm_ckpt=ck, heldout=heldout(jl(rd / "eval_episodes.jsonl")), definition=__doc__)
    mf = rd / "metrics.json"
    m = json.loads(mf.read_text()) if mf.exists() else {}
    m["t053"] = t053
    mf.write_text(json.dumps(m, indent=1))
    last = tr[-1] if tr else None
    print(json.dumps(dict(summary=t053["summary"], wnorm_rows=len(tr), wnorm_first=tr[0] if tr else None,
                          wnorm_last=last, ckpt=ck, heldout=t053["heldout"]), indent=1))


if __name__ == "__main__":
    main()
