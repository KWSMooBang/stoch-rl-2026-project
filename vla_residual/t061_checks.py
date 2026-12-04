"""T061 stage 1 checks for the OpenVLA-OFT base (run via vla_residual/t061_py.sh, RT_TASK=<task>).

A. Determinism of one OFT call: same observation, 5 repeated argmax calls (bitwise equal?), batch-composition
   effect (row alone vs in a batch of 4), and for contrast RLinf's train sampling (temperature 1.6) spread.
B. GRPO group identity: 4 sub-envs reset with one seed -> same qpos / head image / instruction?
C. Repeated episodes: the same seeds run twice (second pass in reversed batch order) -> outcome agreement.
Output: <out>/checks_<task>.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vla_residual import rt_core as R  # noqa: E402


def run_eps(rt, vla, seeds, B):
    """base argmax episodes, batches of B; returns {seed: (once, end)}"""
    E, T = R.H, R.STEP_LIM // R.H
    res = {}
    for b0 in range(0, len(seeds), B):
        ss = seeds[b0:b0 + B]
        idx = list(range(len(ss)))
        obs = rt.reset(idx, ss)
        once = np.zeros(len(ss), bool)
        end = np.zeros(len(ss), bool)
        for _ in range(T):
            acts, _ = vla.act(obs)
            obs, any_, en = rt.step(idx, acts[:, :E].numpy().astype(np.float64))
            once |= np.array(any_)
            end = np.array(en)
        for j, s in enumerate(ss):
            res[int(s)] = (bool(once[j]), bool(end[j]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/outputs/StochRL/t061")
    ap.add_argument("--n_rep_eps", type=int, default=16)
    ap.add_argument("--skip_eps", action="store_true")
    ap.add_argument("--B", type=int, default=2)
    a = ap.parse_args()
    R.setup_env_vars()
    out = {"task": R.TASK}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rt = R.RTBatch(a.B, "rand")
    vla = R.get_vla()
    out["load_s"] = round(time.time() - t0, 1)
    out["mem_after_load_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
    ev = R.load_seeds("eval")

    # ---- A. determinism
    seeds4 = ev[:a.B]
    obs = rt.reset(list(range(a.B)), seeds4)
    out["obs_shapes"] = {k: (list(v.shape) if hasattr(v, "shape") else len(v)) for k, v in obs.items() if v is not None}
    out["instr"] = list(obs["task_descriptions"])
    torch.cuda.reset_peak_memory_stats()
    ts = []
    reps = []
    for _ in range(5):
        torch.cuda.synchronize()
        t1 = time.time()
        acts, f = vla.act(obs)
        torch.cuda.synchronize()
        ts.append(time.time() - t1)
        reps.append((acts.clone(), f.clone()))
    a0, f0 = reps[0]
    out["A_call_s"] = [round(t, 3) for t in ts]
    out["A_peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    out["A_repeat_max_abs_diff_actions"] = max(float((r[0] - a0).abs().max()) for r in reps[1:])
    out["A_repeat_bitwise_equal"] = all(bool(torch.equal(r[0], a0)) for r in reps[1:])
    out["A_repeat_feat_max_abs_diff"] = max(float((r[1] - f0).abs().max()) for r in reps[1:])
    single = []
    for i in range(a.B):
        sub = R.obs_select(obs, [i])
        ai, _ = vla.act(sub)
        single.append(ai[0])
    single = torch.stack(single)
    d = (single - a0).abs()
    out["A_batch_vs_single_max_abs_diff"] = float(d.max())
    out["A_batch_vs_single_frac_entries_differ"] = float((d > 0).float().mean())
    out["A_chunk_shape"] = list(a0.shape)
    # saved obs/actions (reference) + causal-mask contrast (stock 4.57 without the bidirectional mask)
    np.savez_compressed(Path(a.out) / f"parity_obs_{R.TASK}.npz", main_images=obs["main_images"].numpy(),
                        states=obs["states"].numpy(), task_descriptions=np.array(obs["task_descriptions"]),
                        actions=a0.numpy(), feat=f0.cpu().numpy())
    vla.bidir = False
    a_causal, _ = vla.act(obs)
    vla.bidir = True
    out["A_causal_vs_bidir_mean_abs_diff_per_dim"] = (a_causal - a0).abs().mean(dim=(0, 1)).tolist()
    out["A_causal_vs_bidir_max_abs_diff"] = float((a_causal - a0).abs().max())
    out["A_chunk_range_per_dim_row0"] = (a0[0].max(0).values - a0[0].min(0).values).tolist()
    out["A_qpos_row0"] = obs["states"][0].tolist()
    out["A_chunk_first_row0"] = a0[0, 0].tolist()
    # bin width of the 256-bin discretization in action units (BOUNDS normalization: [min, max] -> [-1, 1])
    st = vla.m.norm_stats[vla.m.unnorm_key]["action"]
    lo, hi = np.asarray(st["min"]), np.asarray(st["max"])
    out["A_action_min"], out["A_action_max"] = lo.tolist(), hi.tolist()
    out["A_bin_width"] = ((hi - lo) * 2 / 256 / 2).tolist()
    # contrast: RLinf train sampling (temperature 1.6), same obs, 5 draws
    vla.do_sample, vla.temperature = True, 1.6
    g = torch.Generator().manual_seed(0)
    smp = torch.stack([vla.act(obs, gen=g)[0] for _ in range(5)])
    vla.do_sample, vla.temperature = False, 1.0
    out["A_sampled_T1.6_std_over_draws_mean"] = smp.std(0).mean(dim=(0, 1)).tolist()
    out["A_sampled_T1.6_mean_abs_dev_from_argmax"] = (smp - a0[None]).abs().mean(dim=(0, 1, 2)).tolist()

    # ---- B. GRPO group identity (B envs, one seed; RLinf groups span consecutive epochs on the same seed)
    grp = {}
    for s in R.load_seeds("train")[:2]:
        o = rt.reset(list(range(a.B)), [s] * a.B)
        stt, im = o["states"].float(), o["main_images"].float()
        grp[int(s)] = dict(state_max_diff=float((stt - stt[0:1]).abs().max()),
                           head_img_max_diff=float((im - im[0:1]).abs().max()),
                           head_img_mean_abs_diff=float((im - im[0:1]).abs().mean()),
                           instr_same=len(set(o["task_descriptions"])) == 1)
        aa, _ = vla.act(o)
        grp[int(s)]["base_chunk_max_diff_across_envs"] = float((aa - aa[0:1]).abs().max())
    out["B_group"] = grp

    # ---- C. repeated episodes (second pass reversed order -> different batch partners)
    if not a.skip_eps:
        ss = ev[:a.n_rep_eps]
        t1 = time.time()
        r1 = run_eps(rt, vla, ss, a.B)
        out["C_wall_s_pass1"] = round(time.time() - t1, 1)
        r2 = run_eps(rt, vla, ss[::-1], a.B)
        out["C_n"] = len(ss)
        out["C_once_agree"] = sum(r1[s][0] == r2[s][0] for s in ss)
        out["C_end_agree"] = sum(r1[s][1] == r2[s][1] for s in ss)
        out["C_once_pass1"] = float(np.mean([r1[s][0] for s in ss]))
        out["C_once_pass2"] = float(np.mean([r2[s][0] for s in ss]))
        out["C_end_pass1"] = float(np.mean([r1[s][1] for s in ss]))
        out["C_end_pass2"] = float(np.mean([r2[s][1] for s in ss]))
        out["C_detail"] = {int(s): [r1[s], r2[s]] for s in ss}
    out["max_mem_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    free, tot = torch.cuda.mem_get_info()
    out["device_used_gb_end"] = round((tot - free) / 1e9, 2)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Path(a.out) / f"checks_{R.TASK}.json", "w"), indent=1)
    print("[t061] CHECKS", json.dumps({k: v for k, v in out.items() if k != "C_detail"}), flush=True)


if __name__ == "__main__":
    main()
