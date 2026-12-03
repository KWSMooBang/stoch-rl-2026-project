"""T058 stage 1: base pi0.5 success on RoboTwin adjust_bottle (single process, no Ray).

--mode direct : RTBatch + frozen pi0.5, base chunk executed as is (reference path). Saves raw head features
                (feature standardization stats) and base-chunk statistics (alpha design).
--mode wrapper: the RLinf env class ResidualRoboTwinEnv with u = 0 (residual-0 parity check vs direct).
Both use the eval pi0.5 noise rule (seed, decision, rep) -> paired / bit-comparable.
Output: <out>/episodes_<tag>.jsonl, <out>/summary_<tag>.json, (direct) <out>/stats_<tag>.npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vla_residual import rt_core as R  # noqa: E402


def noise_for(vla, seeds, dec, rep):
    zs = []
    for s in seeds:
        g = torch.Generator().manual_seed(int(s) * 64 + int(dec) + 1_000_003 * rep)
        zs.append(torch.randn(*vla.noise_shape, generator=g))
    return torch.stack(zs)


def run_direct(a, seeds_all, out, tag):
    rt = R.RTBatch(a.B, a.dr)
    vla = R.get_vla()
    E, T = a.exec_len, R.STEP_LIM // a.exec_len
    eps, feats, chunks, qps, t_dec = [], [], [], [], []
    lo = hi = None
    for b0 in range(0, len(seeds_all), a.B):
        seeds = seeds_all[b0:b0 + a.B]
        n = len(seeds)
        idx = list(range(n))
        t0 = time.time()
        obs = rt.reset(idx, seeds)
        t_reset = time.time() - t0
        lo, hi = rt.lo.numpy(), rt.hi.numpy()
        once = np.zeros(n, bool)
        first = np.full(n, -1)
        end = np.zeros(n, bool)
        per_dec_end = []
        for d in range(T):
            t1 = time.time()
            acts, f = vla.act(obs, noise_for(vla, seeds, d, a.rep))
            t_pol = time.time() - t1
            feats.append(f.cpu().numpy().astype(np.float32))
            chunks.append(acts[:, :E].cpu().numpy().astype(np.float32))
            qps.append(obs["states"].cpu().numpy().astype(np.float32))
            ex = acts[:, :E].cpu().numpy().astype(np.float64)
            clipped = float(((ex < lo - 1e-6) | (ex > hi + 1e-6)).mean())
            t2 = time.time()
            obs, any_, en = rt.step(idx, ex)
            t_sim = time.time() - t2
            t_dec.append((t_pol, t_sim))
            any_ = np.array(any_)
            first[(any_) & (~once)] = d
            once |= any_
            end = np.array(en)
            per_dec_end.append(end.tolist())
            print(f"[t058] {tag} b{b0} d{d} once={once.mean():.3f} end={end.mean():.3f} pol={t_pol:.1f}s "
                  f"sim={t_sim:.1f}s clip_out_of_limits={clipped:.4f}", flush=True)
        for j, s in enumerate(seeds):
            eps.append(dict(seed=int(s), once=bool(once[j]), end=bool(end[j]), first_dec=int(first[j]),
                            end_by_dec=[bool(x[j]) for x in per_dec_end], instr=rt.instr[j]))
        print(f"[t058] {tag} batch {b0}: reset {t_reset:.1f}s, running once {np.mean([e['once'] for e in eps]):.3f}"
              f" end {np.mean([e['end'] for e in eps]):.3f} (n={len(eps)})", flush=True)
    np.savez_compressed(out / f"stats_{tag}.npz", feat=np.concatenate(feats), chunk=np.concatenate(chunks),
                        qpos=np.concatenate(qps), lo=lo, hi=hi)
    return eps, t_dec


def run_wrapper(a, seeds_all, out, tag):
    from omegaconf import OmegaConf

    os.environ["VR_LOG_DIR"] = str(out)
    T = R.STEP_LIM // a.exec_len
    eps = []
    env = None
    for b0 in range(0, len(seeds_all), a.B):
        seeds = seeds_all[b0:b0 + a.B]
        cfg = OmegaConf.create({"seed": 0, "auto_reset": False, "ignore_terminations": True, "group_size": 1,
                                "video_cfg": {}, "vla_residual": {
                                    "split": "eval", "exec_len": a.exec_len, "max_decisions": T, "dr": a.dr,
                                    "alpha": [0.0] * R.ADIM, "n_eval": 10 ** 6, "eval_noise_rep": a.rep}})
        if env is None:
            env = R.ResidualRoboTwinEnv(cfg, a.B, 0, 1, None)
        env.pool = list(seeds) + list(seeds)[: a.B - len(seeds)]
        env.reset()
        u = torch.zeros(a.B, 1, R.ADIM)
        for d in range(T):
            _, _, _, _, infos = env.chunk_step(u)
        ep = infos[0]["episode"]
        for j, s in enumerate(seeds):
            eps.append(dict(seed=int(s), once=bool(ep["success_once"][j]), end=bool(ep["success_at_end"][j])))
        print(f"[t058] {tag} batch {b0}: running once {np.mean([e['once'] for e in eps]):.3f} "
              f"end {np.mean([e['end'] for e in eps]):.3f}", flush=True)
    return eps, []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="direct", choices=["direct", "wrapper"])
    ap.add_argument("--dr", default="clean")
    ap.add_argument("--exec_len", type=int, default=50)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--split", default="eval", choices=["eval", "train"])
    ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--out", default="/outputs/StochRL/t058/base")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    R.setup_env_vars()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = a.tag or f"{a.mode}_{a.dr}_E{a.exec_len}_{a.split}{a.offset}_n{a.n}_r{a.rep}"
    seeds = R.load_seeds(a.split)[a.offset:a.offset + a.n]
    t0 = time.time()
    eps, t_dec = (run_direct if a.mode == "direct" else run_wrapper)(a, seeds, out, tag)
    wall = time.time() - t0
    with open(out / f"episodes_{tag}.jsonl", "w") as f:
        for e in eps:
            f.write(json.dumps(e) + "\n")
    once = np.array([e["once"] for e in eps])
    end = np.array([e["end"] for e in eps])
    se = lambda p: float(np.sqrt(p * (1 - p) / len(eps)))  # noqa: E731
    summ = dict(tag=tag, n=len(eps), once=float(once.mean()), once_se=se(once.mean()), end=float(end.mean()),
                end_se=se(end.mean()), wall_s=round(wall, 1), gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                max_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                t_pol_mean=float(np.mean([t[0] for t in t_dec])) if t_dec else None,
                t_sim_mean=float(np.mean([t[1] for t in t_dec])) if t_dec else None, args=vars(a))
    json.dump(summ, open(out / f"summary_{tag}.json", "w"), indent=1)
    print("[t058] SUMMARY", json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
