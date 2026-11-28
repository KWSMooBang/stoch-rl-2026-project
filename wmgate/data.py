"""T043 data assembly (CPU). Privileged decision states for all T017 episodes, branch evaluation rows
(T017 test-split branch, T026/T031 reconstructed deterministic candidates), and T040-repro critic inputs.

  python -m wmgate.data            -> /workspace/stochrl_t043/{states.npz, branch.npz, t040repro_data.npz, data.json}
See wmgate/plan_t043_ko.md sec. 0-1.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from qvgm.data import Feats, buffer as t040_buffer, folds as t040_folds

T017 = Path("/workspace/stochrl_t017")
OUT = Path("/workspace/stochrl_t043")
T026P, T031P = "/outputs/StochRL/t026/branch_rollouts.parquet", "/outputs/StochRL/t031/branch_rollouts.parquet"
K, GAMMA = 5, 0.99

# ---- state layout (continuous 34 + binary 5)
CONT = [("qpos", 8), ("grip_p", 3), ("grip_q", 4), ("obj_p", 3), ("obj_q", 4), ("obj_v", 3), ("plate_p", 3),
        ("obj_plate_rel", 3), ("grip_obj_rel", 3)]
BIN = ["grasp", "finger_contact", "obj_plate_contact", "on_target", "ever_grasped"]
SL, _o = {}, 0
for nm, n in CONT:
    SL[nm] = slice(_o, _o + n); _o += n
NC = _o
BI = {nm: i for i, nm in enumerate(BIN)}
R_ROOT = np.diag([-1.0, -1.0, 1.0])  # robot root q=[0,0,0,1] (wxyz) -> 180 deg about z


def qfix(q):
    return np.where(q[..., :1] < 0, -q, q)


def ep_states(eid):
    p = np.load(T017 / f"privileged/ep{eid:06d}.npz")
    e = np.load(T017 / f"episodes/ep{eid:06d}.npz")
    n = 17
    sp = p["step_pos_carrot"]
    vel = np.zeros((n, 3), np.float32)
    for d in range(2, n):  # dec d == after step 5d-1
        vel[d] = sp[5 * d - 1] - sp[5 * d - 2]
    vel[1] = sp[4] - sp[3]
    c = np.concatenate([e["state"][:n], p["dec_pos_gripper"], qfix(p["dec_q_gripper"]), p["dec_pos_carrot"],
                        qfix(p["dec_q_carrot"]), vel, p["dec_pos_plate"], p["dec_carrot_plate_rel"],
                        p["dec_gripper_carrot_rel"]], 1).astype(np.float32)
    b = np.stack([p["dec_grasping_now"], p["dec_contact_any_finger"], p["dec_obj_plate_force"] > 0,
                  p["dec_src_on_target"], p["dec_ever_grasped"]], 1).astype(np.float32)
    return c, b, p["dec_phase"], e["exec_env"], e["step_success"]


def affine():
    s = np.zeros(7); b = np.zeros(7)
    M, E = [], []
    for eid in [int(x.lstrip("ep")) for x in open(T017 / "split_train.txt").read().split()][:60]:
        e = np.load(T017 / f"episodes/ep{eid:06d}.npz")
        M.append(e["chunk_model"][:, :5, :7].reshape(-1, 7)); E.append(e["chunk_env"][:, :5].reshape(-1, 7))
    M, E = np.concatenate(M).astype(np.float64), np.concatenate(E).astype(np.float64)
    err = 0.0
    for j in range(7):
        X = np.c_[M[:, j], np.ones(len(M))]
        cf = np.linalg.lstsq(X, E[:, j], rcond=None)[0]
        s[j], b[j] = cf
        err = max(err, float(np.abs(X @ cf - E[:, j]).max()))
    return s, b, err


def split_ids():
    return {sp: [int(x.lstrip("ep")) for x in open(T017 / f"split_{sp}.txt").read().split()] for sp in ("train", "val", "test")}


def uv(grip_p, obj_p, plate_p, grasp):
    tgt = plate_p if grasp else obj_p
    r = R_ROOT.T @ (tgt - grip_p)
    h = np.array([r[0], r[1], 0.0])
    u = np.array([1.0, 0.0, 0.0]) if np.linalg.norm(h) < 0.005 else h / np.linalg.norm(h)
    v = np.cross([0.0, 0.0, 1.0], u)
    return u, v


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s, b, aerr = affine()
    to_model = lambda a: ((a - b) / s).astype(np.float32)  # noqa: E731
    ids = split_ids()
    eids = sorted(sum(ids.values(), []))
    split_of = {e: sp for sp, L in ids.items() for e in L}
    S = {}
    C, B, PH, A, SUCC, EID, DEC = [], [], [], [], [], [], []
    for eid in eids:
        c, bb, ph, ex, ss = ep_states(eid)
        S[eid] = (c, bb)
        C.append(c); B.append(bb); PH.append(ph); A.append(to_model(ex).reshape(16, 35))
        SUCC.append(ss.reshape(16, 5).any(1)); EID.append(eid)
    np.savez_compressed(OUT / "states.npz", cont=np.stack(C), bin=np.stack(B), phase=np.stack(PH), act=np.stack(A),
                        succ_in_chunk=np.stack(SUCC), eid=np.array(EID),
                        split=np.array([split_of[e] for e in EID]), act_scale=s, act_bias=b)

    # ---------------- branch rows
    rows = []

    def add(src, sid, eid, d, cand, name, a_env, succ, end, after, kind):
        c, bb = S[eid]
        rows.append(dict(src=src, sid=sid, eid=eid, dec=d, cand=cand, name=name, kind=kind,
                         A=to_model(np.asarray(a_env, np.float64)).reshape(-1), succ=np.asarray(succ, bool),
                         end=np.asarray(end, bool), after=after))

    # T017 branch: test split states (main + ext)
    res = []
    for f in sorted((T017 / "branch").glob("branch_results_*.jsonl")):
        res += [json.loads(l) for l in open(f)]
    R = pd.DataFrame(res)
    R = R[R.split == "test"]
    for sid, g in R.groupby("state_id"):
        cz = np.load(T017 / f"branch/candidates/{sid}.npz")["exec_env"]
        eid, d = int(g.eid.iloc[0]), int(g.decision.iloc[0])
        for cand, h in g.groupby("cand"):
            ak = h.afterK.tolist()
            after = dict(obj_p=np.mean([x["pos_carrot"] for x in ak], 0), grip_p=np.mean([x["pos_gripper"] for x in ak], 0),
                         grasp=np.mean([x["grasping_now"] for x in ak]), finger_contact=np.mean([x["contact_any_finger"] for x in ak]),
                         on_target=np.mean([x["src_on_target"] for x in ak]), ever_grasped=np.mean([x["ever_grasped"] for x in ak]))
            add("t017", sid, eid, d, int(cand), f"vla_{cand}", cz[int(cand)], h.success_once.values, h.success_at_end.values,
                after, "vla")
    # T026: base + 4 pert (reconstructed)
    x = pd.read_parquet(T026P)
    recon = []
    for sid, g in x.groupby("state_id"):
        eid, d = int(g.eid.iloc[0]), int(g.decision.iloc[0])
        c, bb = S[eid]
        ex = np.load(T017 / f"episodes/ep{eid:06d}.npz")["exec_env"][d].astype(np.float64)
        u, v = uv(c[d, SL["grip_p"]], c[d, SL["obj_p"]], c[d, SL["plate_p"]], bool(bb[d, 0]))
        offs = {"+u": u, "-u": -u, "+v": v, "-v": -v}
        for cand, h in g.groupby("cand"):
            h = h.sort_values("rep")
            if h.kind.iloc[0] == "vla" and int(cand) != 0:
                continue
            a = ex.copy()
            name = "base" if int(cand) == 0 else "pert_" + h.pert.iloc[0]
            if int(cand) != 0:
                a[:, :3] += 0.005 * offs[h.pert.iloc[0]]
                m = np.clip((a[:, :3] - b[:3]) / s[:3], -1, 1)
                a[:, :3] = m * s[:3] + b[:3]
            gp = np.stack([np.array(json.loads(t)) for t in h.afterK_pos_gripper])
            after = dict(grip_p=gp.mean(0), grasp=h.afterK_grasping_now.mean(), finger_contact=h.afterK_contact_any_finger.mean(),
                         on_target=h.afterK_src_on_target.mean(), ever_grasped=h.afterK_ever_grasped.mean(), gp_reps=gp)
            add("t026", sid, eid, d, int(cand), name, a, h.success_once.values, h.success_at_end.values, after,
                "base" if int(cand) == 0 else "pert2.5")
    # T031: base, T1, T05, yaw, grip_flip (reconstructed)
    x = pd.read_parquet(T031P)
    for sid, g in x.groupby("state_id"):
        eid, d = int(g.eid.iloc[0]), int(g.decision.iloc[0])
        c, bb = S[eid]
        ex = np.load(T017 / f"episodes/ep{eid:06d}.npz")["exec_env"][d].astype(np.float64)
        u, v = uv(c[d, SL["grip_p"]], c[d, SL["obj_p"]], c[d, SL["plate_p"]], bool(bb[d, 0]))
        for (cand, name), h in g.groupby(["cand", "cand_name"]):
            if name in ("E1", "E3", "u0_ind"):
                continue
            h = h.sort_values("rep")
            a = ex.copy()
            if name.startswith("T"):
                m = 1.0 if name.startswith("T1_") else 0.5
                dv = {"+u": u, "-u": -u, "+v": v, "-v": -v}[name.split("_")[1]]
                a[:, :3] += m * 0.02 * dv
            elif name.startswith("yaw"):
                a[:, 5] += 0.1 if name == "yaw_+" else -0.1
            elif name == "grip_flip":
                a[:, 6] = np.clip(a[:, 6] - 2.0 * np.where(a[:, 6] >= 0, 1.0, -1.0), -1, 1)
            ak = [json.loads(t) for t in h.afterK]
            gp = np.array([q["pos_gripper"] for q in ak])
            after = dict(obj_p=np.mean([q["pos_carrot"] for q in ak], 0), grip_p=gp.mean(0),
                         grasp=np.mean([q["grasping_now"] for q in ak]), on_target=np.mean([q["src_on_target"] for q in ak]),
                         ever_grasped=np.mean([q["ever_grasped"] for q in ak]), gp_reps=gp)
            kind = {"b": "base", "T1": "T1_10cm", "T05": "T05_5cm", "yaw": "yaw", "grip": "grip_flip"}
            kd = "base" if name == "base" else kind[name.split("_")[0]]
            add("t031", sid, eid, d, int(cand), name, a, h.success_once.values, h.success_at_end.values, after, kd)

    # reconstruction check: candidate commanded xyz shift direction vs afterK gripper displacement (world), same rep
    chk = []
    for r in rows:
        if r["src"] == "t017" or r["kind"] == "base" or r["kind"] in ("yaw", "grip_flip"):
            continue
        base = [q for q in rows if q["sid"] == r["sid"] and q["kind"] == "base"][0]
        cmd = R_ROOT @ ((r["A"] - base["A"]).reshape(5, 7)[:, :3] * s[:3]).sum(0)
        disp = (r["after"]["gp_reps"] - base["after"]["gp_reps"]).mean(0)
        chk.append(dict(src=r["src"], kind=r["kind"], cos_xy=float(cmd[:2] @ disp[:2] / (np.linalg.norm(cmd[:2]) * np.linalg.norm(disp[:2]) + 1e-9)),
                        cmd_cm=float(np.linalg.norm(cmd[:2]) * 100), disp_cm=float(np.linalg.norm(disp[:2]) * 100)))
    chk = pd.DataFrame(chk)
    print(chk.groupby(["src", "kind"]).agg(["mean", "median"]).round(3))

    # folds (T040 rule) over T026/T031 episodes
    sid = np.array([r["sid"] for r in rows]); src = np.array([r["src"] for r in rows]); eid = np.array([r["eid"] for r in rows])
    m = src != "t017"
    fold = np.full(len(rows), -1)
    fold[m] = t040_folds(sid[m], eid[m], src[m])
    AFT = ["obj_p", "grip_p", "grasp", "finger_contact", "on_target", "ever_grasped"]
    aft = np.full((len(rows), 10), np.nan)
    for i, r in enumerate(rows):
        a = r["after"]
        if "obj_p" in a: aft[i, 0:3] = a["obj_p"]
        aft[i, 3:6] = a["grip_p"]
        for j, k in enumerate(AFT[2:]):
            if k in a: aft[i, 6 + j] = a[k]
    nrep = max(len(r["succ"]) for r in rows)
    pad = lambda v: np.r_[v.astype(float), np.full(nrep - len(v), np.nan)]  # noqa: E731
    np.savez_compressed(OUT / "branch.npz", src=src, sid=sid, eid=eid, dec=np.array([r["dec"] for r in rows]),
                        cand=np.array([r["cand"] for r in rows]), name=np.array([r["name"] for r in rows]),
                        kind=np.array([r["kind"] for r in rows]), A=np.stack([r["A"] for r in rows]),
                        succ=np.stack([pad(r["succ"]) for r in rows]), end=np.stack([pad(r["end"]) for r in rows]),
                        nrep=np.array([len(r["succ"]) for r in rows]), after=aft, fold=fold)
    # ---- T040-repro critic data (same format as qvgm/data.py), branch MC = reconstructed T026/T031 rows only
    F = Feats()
    bo, ndrop = t040_buffer(F, s, b)
    fold_of_eid = {int(e): int(f) for e, f in zip(eid[m], fold[m])}
    bo["buf_fold"] = np.array([fold_of_eid.get(int(e), -1) for e in bo["buf_eid"]])
    br = dict(br_src=src, br_sid=sid, br_eid=eid, br_dec=np.array([r["dec"] for r in rows]), br_fold=fold,
              br_is_base=np.array([r["kind"] == "base" for r in rows]),
              br_A=np.stack([r["A"] for r in rows]), br_z=np.stack([F.ep(r["eid"])[r["dec"]] for r in rows]))
    G = []
    tt = {}
    for P in (T026P, T031P):
        x = pd.read_parquet(P)
        for k_, h in x.groupby("state_id"):
            tt[k_] = int(h.t.iloc[0])
    xs = {"t026": pd.read_parquet(T026P), "t031": pd.read_parquet(T031P)}
    for r in rows:
        if r["src"] == "t017":
            G.append(np.nan); continue
        x = xs[r["src"]]
        h = x[(x.state_id == r["sid"]) & (x.cand == r["cand"])].sort_values("rep")
        sc = h.success_once.values.astype(bool)
        k = np.where(sc, (h.first_success_t.values - tt[r["sid"]]) // K, 0)
        G.append(float(np.where(sc, GAMMA ** k, 0.0).mean()))
    br["br_G"] = np.array(G)
    br["br_train"] = src != "t017"  # MC label rows used for training (T017 test rows: predict only)
    np.savez_compressed(OUT / "t040repro_data.npz", act_scale=s, act_bias=b, **bo, **br)
    meta = dict(affine_max_err=aerr, n_rows=len(rows),
                n_states={k: int(len(np.unique(sid[src == k]))) for k in ("t017", "t026", "t031")},
                n_rows_by=pd.Series(src).value_counts().to_dict(),
                kinds=pd.Series([f"{r['src']}:{r['kind']}" for r in rows]).value_counts().to_dict(),
                recon_check={f"{a}:{b_}": v for (a, b_), v in chk.groupby(["src", "kind"]).cos_xy.median().round(3).items()},
                recon_disp_cm={f"{a}:{b_}": v for (a, b_), v in chk.groupby(["src", "kind"]).disp_cm.median().round(2).items()},
                t040_buf=int(len(bo["buf_r"])), t040_drop_trunc=ndrop)
    (OUT / "data.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps(meta, indent=1, default=str))


if __name__ == "__main__":
    main()
