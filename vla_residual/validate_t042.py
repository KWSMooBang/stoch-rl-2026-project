"""T042 unit test: vla_residual.rlt_ckpt replaces only the first 2048 dims of "states" by standardized z_rl.

Single process, no Ray, one shared ManiSkill scene, physical GPU 0.
  A) in-situ: during the RLT rollout, at every decision states[:, :2048] == clip((z_raw - mu) / sd, +-5) of the env's
     own z_rl, the internal VLM17 feature is still computed, and states[:, 2048:] equals the E2 obs built from the
     same env state (flag toggled off for one _obs() call).
  B) separate env objects, same seed, same residual sequence, order E2, RLT, E2b, RLTb: base chunk, internal VLM17
     feature and states[:, 2048:] compared bit by bit per decision (E2 vs E2b = run-to-run noise floor, T029).
     Decision 0 must be bitwise identical. Train split (GRPO setting) and eval split (held-out ids, fixed noise).
  C) env z_rl == stage-1 offline z_rl: env reset to T017 val episodes (same seed 0 as T017) -> obs image vs T017
     rgb[0], and raw z_rl at decision 0 vs feats_val.npz (offline, same encode() code, different batch layout).
  D) timing: wall per decision E2 vs RLT, and the encoder's own time per observation.
  CUDA_VISIBLE_DEVICES=0 vla_residual/t042_py.sh vla_residual.validate_t042 --out /outputs/StochRL/t042/val
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from vla_residual import core as V
from vla_residual import rlt as R
from vla_residual.validate import make_cfg

F = V.FEAT_DIM
T017 = Path("/workspace/stochrl_t017")


def rollout(split, ckpt, batch, n_dec, seed, insitu=False):
    kw = dict(group_size=8, auto_reset=False, ignore_term=False) if split == "train" else dict(ignore_term=True)
    cfg = make_cfg(split, n_eval=batch, rlt_ckpt=ckpt, **kw)
    cfg.seed = seed
    env = V.ResidualVLAEnv(cfg, batch, 0, 1, None)
    g = torch.Generator().manual_seed(4242)
    U = 0.5 * torch.randn(n_dec, batch, 1, V.ACT_DIM, generator=g)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    obs, _ = env.reset()
    A, S, FE, chk = [env.a_base.clone().cpu()], [obs["states"].clone().cpu()], [env.feat.clone().cpu()], []

    def check(o):
        if not insitu:
            return
        vla = env.vla
        zs = R.standardize(vla.last_z_raw.to(env.dev), vla.rlt[1], vla.rlt[2])
        a0, f0, z0 = env.a_base.clone(), env.feat.clone(), env.zrl.clone()
        env.rlt_ckpt = None
        o2 = env._obs()["states"]
        env.rlt_ckpt = ckpt
        chk.append(dict(z_block_eq_std_zraw=bool(torch.equal(o[:, :F].to(env.dev), zs)),
                        z_block_eq_env_zrl=bool(torch.equal(o[:, :F].to(env.dev), env.zrl)),
                        rest_eq_e2_obs=bool(torch.equal(o[:, F:].to(env.dev), o2[:, F:])),
                        e2_obs_feat_eq_vlm17=bool(torch.equal(o2[:, :F], env.feat)),
                        z_ne_vlm17=bool(not torch.equal(env.zrl, env.feat)),
                        state_untouched=bool(torch.equal(a0, env.a_base) and torch.equal(f0, env.feat)
                                             and torch.equal(z0, env.zrl)),
                        z_abs_max=float(o[:, :F].abs().max()), shape=list(o.shape)))

    check(obs["states"])
    for d in range(n_dec):
        o, r, te, tr, inf = env.chunk_step(U[d].to(env.device))
        A.append(env.a_base.clone().cpu()); S.append(o[0]["states"].clone().cpu()); FE.append(env.feat.clone().cpu())
        check(o[0]["states"])
    torch.cuda.synchronize()
    wall = (time.perf_counter() - t0) / (n_dec + 1)
    return dict(a=torch.stack(A), s=torch.stack(S), f=torch.stack(FE), eids=env.eids.clone(), chk=chk,
                succ=float(env.success_once.float().mean()), wall_per_dec=wall)


def cmp(x, y):
    ea = (x["a"] == y["a"]).flatten(2).all(-1)
    er = (x["s"][..., F:] == y["s"][..., F:]).all(-1)
    ef = (x["f"] == y["f"]).all(-1)
    return dict(base_chunk_equal_frac=float(ea.float().mean()), base_chunk_equal_dec0=bool(ea[0].all()),
                rest_equal_frac=float(er.float().mean()), rest_equal_dec0=bool(er[0].all()),
                internal_feat_equal_frac=float(ef.float().mean()), internal_feat_equal_dec0=bool(ef[0].all()),
                base_chunk_equal_by_dec=[round(float(v), 3) for v in ea.float().mean(1)],
                base_chunk_max_abs_diff=float((x["a"] - y["a"]).abs().max()),
                eids_equal=bool(torch.equal(x["eids"], y["eids"])))


def offline_match(ckpt, stage1, n):
    """C) env reset on T017 val episodes -> z_rl (raw) at decision 0 vs stage-1 offline z_rl."""
    off = dict(np.load(Path(stage1) / "feats_val.npz"))
    eids = [int(x.strip()[2:]) for x in open(T017 / "split_val.txt") if x.strip()][:n]
    cfg = make_cfg("train", n_eval=n, rlt_ckpt=ckpt, group_size=1, auto_reset=False, ignore_term=False)
    cfg.seed = 0  # T017 reset(seed=0)
    env = V.ResidualVLAEnv(cfg, n, 0, 1, None)
    env._draw_eids = lambda k: torch.tensor(eids[:k])
    obs, _ = env.reset()
    assert env.eids.tolist() == eids
    z_env = env.vla.last_z_raw.float().cpu().numpy()
    rows = []
    # image check: the wrapper does not keep the raw obs; a second identical reset reproduces the pi0.5 input image
    wobs, _ = env.inner.reset(seed=0, options={"episode_id": torch.tensor(eids).to(env.dev)})
    im_env = wobs["main_images"].cpu().numpy()
    for i, e in enumerate(eids):
        j = np.nonzero((off["eid"] == e) & (off["d"] == 0))[0][0]
        zo = off["z_rl"][j]
        rgb0 = np.load(T017 / "episodes" / f"ep{e:06d}.npz")["rgb"][0]
        rows.append(dict(eid=e, img_equal=bool(np.array_equal(rgb0, im_env[i])),
                         img_max_abs=int(np.abs(rgb0.astype(int) - im_env[i].astype(int)).max()),
                         z_max_abs=float(np.abs(z_env[i] - zo).max()),
                         z_rel=float(np.linalg.norm(z_env[i] - zo) / np.linalg.norm(zo)),
                         z_cos=float(z_env[i] @ zo / np.linalg.norm(z_env[i]) / np.linalg.norm(zo))))
    zstd_med = float(np.median(off["z_rl"].std(0)))
    # C2) same T017 images through the env's VLABase.act (env batch layout, env noise) -> isolates the code path
    from vla_residual.rlt_stage1 import load_goals

    goals = load_goals()
    rgb = np.stack([np.load(T017 / "episodes" / f"ep{e:06d}.npz")["rgb"][0] for e in eids])
    st = np.stack([np.load(T017 / "episodes" / f"ep{e:06d}.npz")["state"][0] for e in eids])
    o = dict(main_images=torch.from_numpy(rgb).to(env.dev), states=torch.from_numpy(st).to(env.dev),
             task_descriptions=[goals[e] for e in eids])
    env.vla.act(o, env._noise(torch.arange(n)))
    z2 = env.vla.last_z_raw.float().cpu().numpy()
    c2 = []
    for i, e in enumerate(eids):
        j = np.nonzero((off["eid"] == e) & (off["d"] == 0))[0][0]
        zo = off["z_rl"][j]
        c2.append(dict(z_rel=float(np.linalg.norm(z2[i] - zo) / np.linalg.norm(zo)),
                       z_cos=float(z2[i] @ zo / np.linalg.norm(z2[i]) / np.linalg.norm(zo)),
                       z_max_abs=float(np.abs(z2[i] - zo).max())))
    pix = np.abs(rgb.astype(int) - im_env.astype(int)).max(-1)
    img = dict(frac_pixels_diff=float((pix > 0).mean()), frac_pixels_diff_gt16=float((pix > 16).mean()),
               mean_abs=float(np.abs(rgb.astype(int) - im_env.astype(int)).mean()))
    return dict(n=n, rows=rows, img_diff=img, C2_same_images=dict(
        z_rel_max=max(r["z_rel"] for r in c2), z_cos_min=min(r["z_cos"] for r in c2),
        z_max_abs_max=max(r["z_max_abs"] for r in c2)), all_img_equal=all(r["img_equal"] for r in rows),
                z_rel_max=max(r["z_rel"] for r in rows), z_cos_min=min(r["z_cos"] for r in rows),
                z_max_abs_max=max(r["z_max_abs"] for r in rows), offline_dim_std_median=zstd_med)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/workspace/stochrl_t042/stage1/rlt_ckpt.pt")
    ap.add_argument("--stage1", default="/workspace/stochrl_t042/stage1")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--n_dec", type=int, default=16)
    ap.add_argument("--n_dec_eval", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="/outputs/StochRL/t042/val")
    ap.add_argument("--only_c", action="store_true", help="run only check C (offline match) -> units_t042_c.json")
    a = ap.parse_args()
    t0 = time.time()
    if a.only_c:
        c = offline_match(a.ckpt, a.stage1, a.batch)
        c["wall_s"] = time.time() - t0
        Path(a.out).mkdir(parents=True, exist_ok=True)
        Path(a.out, "units_t042_c.json").write_text(json.dumps(c, indent=1))
        print(json.dumps({k: v for k, v in c.items() if k != "rows"}, indent=1))
        return
    res = dict(gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), batch=a.batch, seed=a.seed, obs_dim=V.OBS_DIM, ckpt=a.ckpt)
    for split, nd in (("train", a.n_dec), ("eval", a.n_dec_eval)):
        Rr = {}
        for name, ck in (("E2", None), ("RLT", a.ckpt), ("E2b", None), ("RLTb", a.ckpt)):
            if ck is None:  # E2 rollouts: the shared VLABase keeps its encoder loaded but env ignores it
                pass
            Rr[name] = rollout(split, ck, a.batch, nd, a.seed, insitu=(name == "RLT"))
            print(f"[{split}] {name} done succ_once {Rr[name]['succ']:.3f} wall/dec {Rr[name]['wall_per_dec']:.2f}s "
                  f"{time.time() - t0:.0f}s", flush=True)
        chk = Rr["RLT"]["chk"]
        out = dict(
            n_dec=nd,
            A_insitu=dict(n_checks=len(chk), **{k: all(c[k] for c in chk) for k in
                                                ("z_block_eq_std_zraw", "z_block_eq_env_zrl", "rest_eq_e2_obs",
                                                 "e2_obs_feat_eq_vlm17", "z_ne_vlm17", "state_untouched")},
                          z_abs_max=max(c["z_abs_max"] for c in chk), shape=chk[0]["shape"]),
            B_e2_feat_block_eq_internal=bool(torch.equal(Rr["E2"]["s"][..., :F], Rr["E2"]["f"])),
            B_RLT_vs_E2=cmp(Rr["RLT"], Rr["E2"]), B_RLT_vs_E2b=cmp(Rr["RLT"], Rr["E2b"]),
            B_RLTb_vs_E2b=cmp(Rr["RLTb"], Rr["E2b"]),
            B_floor_E2_vs_E2b=cmp(Rr["E2"], Rr["E2b"]), B_floor_RLT_vs_RLTb=cmp(Rr["RLT"], Rr["RLTb"]),
            success_once={k: v["succ"] for k, v in Rr.items()},
            wall_per_dec={k: v["wall_per_dec"] for k, v in Rr.items()})
        A = out["A_insitu"]
        cross = min(out[k]["base_chunk_equal_frac"] for k in ("B_RLT_vs_E2", "B_RLT_vs_E2b", "B_RLTb_vs_E2b"))
        floor = min(out[k]["base_chunk_equal_frac"] for k in ("B_floor_E2_vs_E2b", "B_floor_RLT_vs_RLTb"))
        out["cross_min_equal_frac"], out["floor_min_equal_frac"] = cross, floor
        out["pass_strict"] = bool(
            all(A[k] for k in ("z_block_eq_std_zraw", "z_block_eq_env_zrl", "rest_eq_e2_obs", "e2_obs_feat_eq_vlm17",
                               "z_ne_vlm17", "state_untouched"))
            and A["shape"] == [a.batch, V.OBS_DIM] and A["z_abs_max"] <= R.ZCLIP and out["B_e2_feat_block_eq_internal"]
            and all(out[k]["base_chunk_equal_dec0"] and out[k]["rest_equal_dec0"] and out[k]["internal_feat_equal_dec0"]
                    and out[k]["eids_equal"] for k in ("B_RLT_vs_E2", "B_RLT_vs_E2b", "B_RLTb_vs_E2b")))
        out["pass_all_decisions_bitwise"] = bool(cross == 1.0)
        res[split] = out
    vla = V.get_vla()
    res["D_encoder_ms_per_obs"] = 1000 * vla.rlt_time / max(vla.rlt_calls, 1)
    res["C_offline_match"] = offline_match(a.ckpt, a.stage1, a.batch)
    print(json.dumps(res["C_offline_match"], indent=1), flush=True)
    res["wall_s"] = time.time() - t0
    res["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    res["pass"] = bool(res["train"]["pass_strict"] and res["eval"]["pass_strict"]
                       and res["C_offline_match"]["z_cos_min"] > 0.999)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path(a.out, "units_t042.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "C_offline_match"}, indent=1))
    raise SystemExit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
