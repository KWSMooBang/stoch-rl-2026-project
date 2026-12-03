"""T057 stage-1 (3): replay alignment check on RLinf auto-saved trajectories (algorithm.replay_buffer.auto_save).

obs "states" layout (core.py _obs): [feat 2048 | qpos 8 | base chunk 5x7 | t/16]. For every stored transition
(o, a, r, o', term, trunc) checks:
  C1  non-done rows: o'[t] == o[t+1] (same trajectory) and o'[last] == o[first] of the next trajectory (bitwise)
  C2  decision clock: dec(o') == dec(o) + 1 for every row (o' of a done row = pre-reset final obs)
  C3  done rows: o[t+1] is a NEW episode (dec 0; base chunk and qpos differ from the final obs)
  C4  r == 1 <=> terminated; truncated only at dec(o') == 16 or at an eval interruption (dec(o') < 16, r == 0)
  C5  stored action == forward_inputs action; |a| <= 1 for SAC (tanh space)
usage: python -m vla_residual.t057_replay_check <replay_dir> [--json out.json]
"""
import argparse
import glob
import json
import os

import torch

F, Q, BC = 2048, 8, 35
T_COL = F + Q + BC


def dec(st):
    return torch.round(st[..., T_COL] * 16).long()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("replay_dir")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.replay_dir, "**", "*.pt"), recursive=True),
                   key=lambda p: int("".join(c for c in os.path.basename(p).split("_")[1] if c.isdigit()) or 0)
                   if "_" in os.path.basename(p) else 0)
    trajs = [torch.load(f, map_location="cpu", weights_only=False) for f in files]
    print(f"{len(trajs)} trajectories; keys {sorted(trajs[0].keys())}")
    t0 = trajs[0]
    for k in ("actions", "rewards", "terminations", "truncations", "dones"):
        if t0.get(k) is not None:
            print(f"  {k} {tuple(t0[k].shape)} {t0[k].dtype}")
    for k in ("curr_obs", "next_obs", "forward_inputs"):
        print(f"  {k}: " + ", ".join(f"{kk}{tuple(v.shape)}" for kk, v in t0[k].items() if hasattr(v, "shape")))
    R = dict(n_traj=len(trajs), n=0, c1_fail=0, c1_cross_fail=0, c1_checked=0, c2_fail=0, c3_fail=0, c3_checked=0,
             c4_fail=0, n_term=0, n_trunc16=0, n_trunc_int=0, c5_fail=0, a_absmax=0.0)
    prev = None
    for tr in trajs:
        o = tr["curr_obs"]["states"].float()
        o2 = tr["next_obs"]["states"].float()
        r = tr["rewards"].float().reshape(o.shape[0], o.shape[1], -1).sum(-1)
        flag = lambda k: tr[k][tr[k].shape[0] - o.shape[0]:].reshape(o.shape[0], o.shape[1], -1).any(-1)  # RLinf _flatten_trajectory drops the leading boundary row
        te = flag("terminations")
        tu = flag("truncations")
        dn = te | tu
        act = tr["actions"].float().reshape(o.shape[0], o.shape[1], -1)
        T, B = o.shape[:2]
        R["n"] += T * B
        d0, d1 = dec(o), dec(o2)
        R["c2_fail"] += int((d1 != d0 + 1).sum())
        for t in range(T):
            nd = ~dn[t]
            if t + 1 < T:
                eq = (o2[t] == o[t + 1]).all(-1)
                R["c1_checked"] += int(nd.sum())
                R["c1_fail"] += int((nd & ~eq).sum())
                m = dn[t]
                R["c3_checked"] += int(m.sum())
                new = (dec(o[t + 1]) == 0) & (o[t + 1][:, F + Q:T_COL] != o2[t][:, F + Q:T_COL]).any(-1) & \
                      (o[t + 1][:, F:F + Q] != o2[t][:, F:F + Q]).any(-1)
                R["c3_fail"] += int((m & ~new).sum())
        if prev is not None:
            po2, pdn = prev
            eq = (po2 == o[0]).all(-1)
            R["c1_cross_fail"] += int((~pdn & ~eq).sum())
            R["c1_checked"] += int((~pdn).sum())
            new = dec(o[0]) == 0
            R["c3_checked"] += int(pdn.sum())
            R["c3_fail"] += int((pdn & ~new).sum())
        prev = (o2[-1], dn[-1])
        R["c4_fail"] += int(((r > 0.5) != te).sum())
        R["n_term"] += int(te.sum())
        R["n_trunc16"] += int((tu & (d1 == 16)).sum())
        R["n_trunc_int"] += int((tu & (d1 < 16)).sum())
        R["c4_fail"] += int((tu & (d1 < 16) & (r != 0)).sum())
        R["c4_fail"] += int((tu & (d1 > 16)).sum())
        fa = tr["forward_inputs"].get("action")
        if fa is not None:
            R["c5_fail"] += int((fa.float().reshape(act.shape) != act).any(-1).sum())
        R["a_absmax"] = max(R["a_absmax"], float(act.abs().max()))
    R["reward_mean"] = None
    print(json.dumps(R, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(R, f, indent=1)


if __name__ == "__main__":
    main()
