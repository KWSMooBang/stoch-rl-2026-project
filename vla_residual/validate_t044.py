"""T044 pre-training validation (single process, no Ray, physical GPU 0; one shared ManiSkill scene of size B).

  restore : bank snapshot restore -> frozen pi0.5 with the LOGGED T017 noise. Per state: elapsed == 5d, restored qpos /
            image vs the logged obs, first chunk vs the logged chunk (T026 cand0_recompute_maxdiff), then pi0.5
            continuation (logged noise) to t=80: per-decision chunk agreement and outcome agreement (success_once /
            success_at_end from d) with the logged episode (T026 style). 8 states per category C1..C4.
  group   : ResidualVLAEnv train split with the real bank setting (p_c0 0.5, group 8). Several full resets: all 8 slots
            of a group have identical sim state (qpos, privileged object / gripper poses, rendered image), dec = d,
            eid; bank rows match the logged T017 state; then u = 0 rollout to the end: bank rows truncate exactly
            after 16 - d decisions (or terminate on success earlier).
  c0      : (a) restore_rows leaves non-bank rows bit-identical (state dict rows + rendered image + qpos);
            (b) E2 env (reset_bank null) vs bank env with p_c0 = 1.0 (all C0), same seed, same residual sequence,
            order E2, P1, E2', P1' (order-swapped repeat; E2 vs E2' = PhysX/pi0.5 noise floor). Decision 0 must be
            bitwise identical, eids identical.
usage: vla_residual/t044_py.sh vla_residual.validate_t044 --test all --out /outputs/StochRL/t044/val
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
from vla_residual import reset_bank as RB
from vla_residual.validate import make_cfg

BANK = Path(__file__).resolve().parent / "t044_bank.json"
BANK_CFG = lambda p: dict(path=str(BANK), p_c0=p, w=dict(C1=1.0, C2=1.0, C3=1.0, C4=1.0))  # noqa: E731


def make_env(B, bank_p=None, seed=0):
    extra = {} if bank_p is None else dict(reset_bank=BANK_CFG(bank_p))
    cfg = make_cfg("train", group_size=8, auto_reset=False, ignore_term=False, **extra)
    cfg.seed = seed
    return V.ResidualVLAEnv(cfg, B, 0, 1, None)


def priv(env):
    p = V.priv_state(env.inner)
    return torch.cat([p["carrot_w"], p["plate_w"], p["ee"], p["fingers"][:, None], p["grasp"][:, None].float()], 1)


def images(env):
    base = env.inner.env.unwrapped
    return env.inner._wrap_obs(base.get_obs())["main_images"]


# ---------------------------------------------------------------- restore fidelity
def test_restore(B, per_cat):
    meta = json.loads(BANK.read_text())
    rng = np.random.RandomState(44)
    states = []
    for c in RB.CATS:
        pool = [s for s in meta["states"] if s["cat"] == c]
        states += [pool[i] for i in rng.choice(len(pool), per_cat, replace=False)]
    env = make_env(B)
    inner, vla = env.inner, env.vla
    base = inner.env.unwrapped
    lo, hi = env.lo, env.hi
    src = RB.SRC
    rows = []
    for b0 in range(0, len(states), B):
        S = states[b0:b0 + B]
        n = len(S)
        pad = S + [S[-1]] * (B - n)
        eps = {s["eid"]: np.load(src / "episodes" / f"ep{s['eid']:06d}.npz") for s in pad}
        prv = {s["eid"]: np.load(src / "privileged" / f"ep{s['eid']:06d}.npz") for s in pad}
        eids = torch.tensor([s["eid"] for s in pad])
        inner.reset(seed=0, options={"episode_id": eids.to(env.dev)})
        snaps = [torch.load(src / "snapshots" / f"ep{s['eid']:06d}.pt", weights_only=False)[s["d"]] for s in pad]
        wobs = RB.restore_rows(inner, list(range(B)), snaps)
        inner._vr_owner = None
        d = torch.tensor([s["d"] for s in pad])
        el_ok = (base._elapsed_steps.cpu().long() == 5 * d).tolist()
        qd = [float(np.abs(wobs["states"][i].cpu().numpy() - eps[s["eid"]]["state"][s["d"]]).max()) for i, s in enumerate(pad)]
        imd = [float(np.abs(wobs["main_images"][i].cpu().numpy().astype(np.float32)
                            - eps[s["eid"]]["rgb"][s["d"]].astype(np.float32)).mean()) for i, s in enumerate(pad)]
        cur = d.clone()
        chunk_diff = [[] for _ in range(B)]
        pos_diff = [[] for _ in range(B)]
        s_once = torch.zeros(B, dtype=torch.bool)
        s_end = torch.zeros(B, dtype=torch.bool)
        for step_dec in range(16):
            live = cur < 16
            if not live.any():
                break
            nz = torch.stack([torch.from_numpy(eps[s["eid"]]["noise"][min(int(cur[i]), 15)]) for i, s in enumerate(pad)])
            acts, _ = vla.act(wobs, nz.to(vla.pol.device))
            acts = acts.cpu()
            for i, s in enumerate(pad):
                if live[i]:
                    chunk_diff[i].append(float((acts[i] - torch.from_numpy(eps[s["eid"]]["chunk_env"][int(cur[i])][:5])).abs().max()))
            for k in range(5):
                a = torch.max(torch.min(acts[:, k].to(env.dev), hi), lo)
                wobs_k, _, _, _, info = env._sim_step(a, render=(k == 4))
                sc = info["success"].cpu().bool() & live
                s_once |= sc
                s_end = torch.where(live, info["success"].cpu().bool(), s_end)
            wobs = wobs_k
            cur = cur + live.long()
            p = V.priv_state(inner)
            for i, s in enumerate(pad):
                if live[i]:
                    pos_diff[i].append(float(np.abs(p["carrot_w"][i].cpu().numpy() - prv[s["eid"]]["dec_pos_carrot"][int(cur[i])]).max()))
        for i, s in enumerate(S):
            ep = eps[s["eid"]]
            lo_once = bool(ep["step_success"][5 * s["d"]:].any())
            lo_end = bool(ep["step_success"][-1])
            cd = chunk_diff[i]
            first_div = next((j for j, x in enumerate(cd) if x > 1e-3), len(cd))
            rows.append(dict(eid=s["eid"], d=s["d"], cat=s["cat"], elapsed_ok=bool(el_ok[i]), qpos_maxdiff=qd[i],
                             img_meanabsdiff=imd[i], chunk0_maxdiff=cd[0], chunk_match_decisions=first_div,
                             n_decisions=len(cd), carrot_pos_maxdiff_next=pos_diff[i][0] if pos_diff[i] else None,
                             carrot_pos_maxdiff_end=pos_diff[i][-1] if pos_diff[i] else None,
                             once=bool(s_once[i]), end=bool(s_end[i]), logged_once=lo_once, logged_end=lo_end))
        print(f"[restore] batch {b0 // B}: {n} states done", flush=True)
    r = rows
    summ = dict(
        n=len(r), elapsed_ok=all(x["elapsed_ok"] for x in r),
        qpos_maxdiff_max=max(x["qpos_maxdiff"] for x in r), img_meanabsdiff_max=max(x["img_meanabsdiff"] for x in r),
        chunk0_match_frac=float(np.mean([x["chunk0_maxdiff"] < 1e-3 for x in r])),
        chunk0_maxdiff_median=float(np.median([x["chunk0_maxdiff"] for x in r])),
        traj_full_match_frac=float(np.mean([x["chunk_match_decisions"] == x["n_decisions"] for x in r])),
        carrot_next_match_frac=float(np.mean([x["carrot_pos_maxdiff_next"] < 1e-3 for x in r])),
        once_agree=float(np.mean([x["once"] == x["logged_once"] for x in r])),
        end_agree=float(np.mean([x["end"] == x["logged_end"] for x in r])),
        once_restored=float(np.mean([x["once"] for x in r])), once_logged=float(np.mean([x["logged_once"] for x in r])),
        by_cat={c: dict(n=sum(x["cat"] == c for x in r),
                        once_agree=float(np.mean([x["once"] == x["logged_once"] for x in r if x["cat"] == c])),
                        chunk0_match=float(np.mean([x["chunk0_maxdiff"] < 1e-3 for x in r if x["cat"] == c])),
                        once_restored=float(np.mean([x["once"] for x in r if x["cat"] == c])),
                        once_logged=float(np.mean([x["logged_once"] for x in r if x["cat"] == c])))
                for c in RB.CATS})
    summ["chunk0_within_0.01_frac"] = float(np.mean([x["chunk0_maxdiff"] < 0.01 for x in r]))
    # bf16 batch-composition differences make the recomputed chunk differ at the ~3e-3 level (T026 restore test: max
    # 0.0036, same value 0.0032 for ep435244_d03 here); the criterion is the T026 one: outcome agreement.
    summ["pass"] = bool(summ["elapsed_ok"] and summ["qpos_maxdiff_max"] == 0.0 and summ["chunk0_maxdiff_median"] < 0.005
                        and summ["once_agree"] >= 0.9)
    return dict(summary=summ, rows=rows)


# ---------------------------------------------------------------- group identity + remaining decisions
def test_group(B, n_resets):
    env = make_env(B, bank_p=0.5)
    G = env.group_size
    src = RB.SRC
    out = []
    for r in range(n_resets):
        obs, _ = env.reset()
        pv = priv(env).cpu()
        img = images(env).cpu().float()
        img2 = images(env).cpu().float()  # re-render without any state change = renderer noise floor
        q = env.qpos.cpu()
        for g in range(B // G):
            sl = slice(g * G, (g + 1) * G)
            c, d0, e = int(env.cat[g * G]), int(env.d0[g * G]), int(env.eids[g * G])
            rec = dict(reset=r, group=g, cat=c, d0=d0, eid=e,
                       same_cat=bool((env.cat[sl] == c).all()), same_d=bool((env.dec[sl].cpu() == d0).all()),
                       same_eid=bool((env.eids[sl] == e).all()),
                       priv_identical=bool((pv[sl] == pv[g * G]).all()), qpos_identical=bool((q[sl] == q[g * G]).all()),
                       img_identical=bool((img[sl] == img[g * G]).all()),
                       priv_maxdiff=float((pv[sl] - pv[g * G]).abs().max()),
                       img_meanabsdiff=float((img[sl] - img[g * G]).abs().mean()),
                       img_rerender_meanabsdiff=float((img2[sl] - img[sl]).abs().mean()),
                       t_obs=float(obs["states"][g * G, -1]))
            if c > 0:
                ep = np.load(src / "episodes" / f"ep{e:06d}.npz")
                rec["qpos_vs_logged_maxdiff"] = float(np.abs(q[g * G].numpy() - ep["state"][d0]).max())
            out.append(rec)
        # u = 0 rollout to the end: when does each row end?
        end_at = torch.full((B,), -1)
        term_any = torch.zeros(B, dtype=torch.bool)
        for k in range(16):
            o, rew, te, tr, inf = env.chunk_step(torch.zeros(B, 1, V.ACT_DIM, device=env.device))
            done = (te[:, 0] | tr[:, 0]).cpu()
            new = done & (end_at < 0)
            end_at[new] = k + 1
            term_any |= te[:, 0].cpu() & new
        for g in range(B // G):
            rec = out[-(B // G) + g]
            sl = slice(g * G, (g + 1) * G)
            rec["n_dec_run"] = end_at[sl].tolist()
            rec["terminated"] = term_any[sl].tolist()
            rec["trunc_ok"] = all((t or n == 16 - rec["d0"]) for n, t in zip(end_at[sl].tolist(), term_any[sl].tolist()))
            rec["success_frac"] = float(env.success_once[sl].float().mean())
        print(f"[group] reset {r}: cats {[out[-(B // G) + g]['cat'] for g in range(B // G)]}", flush=True)
    keys = ("same_cat", "same_d", "same_eid", "qpos_identical", "trunc_ok")
    summ = {k: all(x[k] for x in out) for k in keys + ("priv_identical", "img_identical")}
    for k in ("priv_maxdiff", "img_meanabsdiff", "img_rerender_meanabsdiff"):
        for c, nm in ((lambda x: x["cat"] == 0, "C0"), (lambda x: x["cat"] > 0, "bank")):
            v = [x[k] for x in out if c(x)]
            summ[f"{k}_max_{nm}"] = max(v) if v else None
    # sim state (qpos, eid, d) must be identical; priv poses within 1e-4 m (float noise of the per-scene offsets) and
    # images at the renderer noise level, and bank groups no worse than C0 groups (the E2 group construction).
    tol_img = 2 * max(summ["img_rerender_meanabsdiff_max_C0"] or 0, summ["img_meanabsdiff_max_C0"] or 0) + 0.01
    summ["t_obs_ok"] = all(abs(x["t_obs"] - x["d0"] / 16) < 1e-6 for x in out)
    bq = [x["qpos_vs_logged_maxdiff"] for x in out if x["cat"] > 0]
    summ["bank_qpos_vs_logged_maxdiff_max"] = max(bq) if bq else None
    summ["n_groups"] = len(out)
    summ["cat_counts"] = {f"C{c}": sum(x["cat"] == c for x in out) for c in range(5)}
    summ["u0_success_by_cat"] = {f"C{c}": float(np.mean([x["success_frac"] for x in out if x["cat"] == c]))
                                 for c in range(5) if any(x["cat"] == c for x in out)}
    summ["pass"] = bool(all(summ[k] for k in keys) and summ["t_obs_ok"] and summ["priv_maxdiff_max_bank"] < 1e-4
                        and summ["img_meanabsdiff_max_bank"] <= tol_img)
    return dict(summary=summ, groups=out)


# ---------------------------------------------------------------- C0 identity
def test_c0(B, n_dec):
    res = {}
    # (a) restore_rows must leave other rows untouched
    env = make_env(B)
    meta = json.loads(BANK.read_text())
    obs, _ = env.reset()
    base = env.inner.env.unwrapped
    sd0 = RB._tree(lambda t: t.clone(), base.get_state_dict())
    img0 = images(env).clone()
    rows = list(range(B // 2, B))
    st = [s for s in meta["states"] if s["cat"] == "C3"][: len(rows)]
    eids = env.eids.clone()
    eids[rows] = torch.tensor([s["eid"] for s in st])
    env.inner.reset(seed=env.seed, options={"episode_id": eids.to(env.dev)})
    sd_pre = RB._tree(lambda t: t.clone(), base.get_state_dict())
    img_pre = images(env).clone()
    snaps = [torch.load(RB.SRC / "snapshots" / f"ep{s['eid']:06d}.pt", weights_only=False)[s["d"]] for s in st]
    wobs = RB.restore_rows(env.inner, rows, snaps)
    sd1 = base.get_state_dict()
    keep = list(range(B // 2))

    def rows_equal(a, b):
        if isinstance(a, dict):
            return all(rows_equal(a[k], b[k]) for k in a)
        if isinstance(a, torch.Tensor):
            return bool(torch.equal(a[keep], b[keep]))
        return True

    def rows_maxdiff(a, b, pre=""):
        if isinstance(a, dict):
            out = {}
            for k in a:
                out.update(rows_maxdiff(a[k], b[k], f"{pre}{k}/"))
            return out
        if isinstance(a, torch.Tensor):
            return {pre[:-1]: float((a[keep].double() - b[keep].double()).abs().max())}
        return {}

    md = rows_maxdiff(sd_pre, sd1)
    res["a_untouched_rows_state_dict_maxdiff"] = max(md.values())
    res["a_untouched_rows_state_dict_keys_nonzero"] = {k: v for k, v in md.items() if v > 0}
    img_rr = images(env).clone()  # re-render after restore (no state change)
    res["a_untouched_rows_img_meanabsdiff"] = float((img_pre[keep].float() - wobs["main_images"][keep].float().to(img_pre.device)).abs().mean())
    res["a_rerender_img_meanabsdiff"] = float((img_rr[keep].float() - wobs["main_images"][keep].float().to(img_rr.device)).abs().mean())
    res["a_untouched_rows_state_dict_equal"] = rows_equal(sd_pre, sd1)
    res["a_untouched_rows_image_equal"] = bool(torch.equal(img_pre[keep].cpu(), wobs["main_images"][keep].cpu()))
    res["a_reset_twice_same_c0_rows"] = rows_equal(sd0, sd_pre) and bool(torch.equal(img0[keep], img_pre[keep]))
    env.inner._vr_owner = None
    # (b) E2 vs all-C0 bank
    g = torch.Generator().manual_seed(4242)
    U = 0.5 * torch.randn(n_dec, B, 1, V.ACT_DIM, generator=g)

    def roll(bank_p):
        e = make_env(B, bank_p=bank_p)
        o, _ = e.reset()
        A, S = [e.a_base.clone().cpu()], [o["states"].clone().cpu()]
        for d in range(n_dec):
            o, r, te, tr, inf = e.chunk_step(U[d].to(e.device))
            A.append(e.a_base.clone().cpu()); S.append(o[0]["states"].clone().cpu())
        return dict(a=torch.stack(A), s=torch.stack(S), eids=e.eids.clone(), cat=e.cat.clone(),
                    succ=e.success_once.clone().cpu())

    R = {}
    for name, p in (("E2", None), ("P1", 1.0), ("E2b", None), ("P1b", 1.0)):
        R[name] = roll(p)
        print(f"[c0] {name} done", flush=True)

    def cmp(x, y):
        ea = (x["a"] == y["a"]).flatten(2).all(-1)
        es = (x["s"] == y["s"]).all(-1)
        return dict(states_equal_dec0=bool(es[0].all()), base_chunk_equal_dec0=bool(ea[0].all()),
                    states_equal_frac=float(es.float().mean()), base_chunk_equal_frac=float(ea.float().mean()),
                    eids_equal=bool(torch.equal(x["eids"], y["eids"])),
                    success_equal_frac=float((x["succ"] == y["succ"]).float().mean()))

    res["b_P1_all_C0"] = bool((R["P1"]["cat"] == 0).all() and (R["P1b"]["cat"] == 0).all())
    for a, b in (("E2", "P1"), ("E2b", "P1"), ("E2b", "P1b"), ("E2", "E2b"), ("P1", "P1b")):
        res[f"b_{a}_vs_{b}"] = cmp(R[a], R[b])
    cross = [res[f"b_{a}_vs_{b}"] for a, b in (("E2", "P1"), ("E2b", "P1"), ("E2b", "P1b"))]
    res["pass"] = bool(res["a_untouched_rows_state_dict_maxdiff"] < 1e-5
                       and res["a_untouched_rows_img_meanabsdiff"] <= 2 * res["a_rerender_img_meanabsdiff"] + 0.01
                       and res["b_P1_all_C0"] and all(c["states_equal_dec0"] and c["base_chunk_equal_dec0"]
                                                      and c["eids_equal"] for c in cross))
    res["cross_min_states_equal_frac"] = min(c["states_equal_frac"] for c in cross)
    res["floor_E2_vs_E2b_states_equal_frac"] = res["b_E2_vs_E2b"]["states_equal_frac"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="all", choices=["all", "restore", "group", "c0"])
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument("--per_cat", type=int, default=8)
    ap.add_argument("--n_resets", type=int, default=4)
    ap.add_argument("--n_dec", type=int, default=16)
    ap.add_argument("--out", default="/outputs/StochRL/t044/val")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    tests = ["restore", "group", "c0"] if a.test == "all" else [a.test]
    allres = {}
    for t in tests:
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        r = dict(restore=lambda: test_restore(a.B, a.per_cat), group=lambda: test_group(a.B, a.n_resets),
                 c0=lambda: test_c0(a.B, a.n_dec))[t]()
        r["wall_s"] = time.time() - t0
        r["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
        r["gpu"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        Path(a.out, f"{t}.json").write_text(json.dumps(r, indent=1))
        s = r.get("summary", r)
        print(t, json.dumps({k: v for k, v in s.items() if not isinstance(v, (list,))}, indent=1), flush=True)
        allres[t] = bool(s["pass"])
    print("PASS" if all(allres.values()) else f"FAIL {allres}")
    raise SystemExit(0 if all(allres.values()) else 1)


if __name__ == "__main__":
    main()
