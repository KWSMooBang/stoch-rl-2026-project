"""T044: reset bank (start-state curriculum) for the E2 GRPO residual.

Bank source: T017 buffer (/workspace/stochrl_t017), TRAIN split only (split_train.txt, 350 episodes). Each
snapshots/epXXXXXX.pt is a list of 17 single-env snapshots (decision 0..16: physx state incl. controller targets,
task counter consecutive_grasp, episode_stats, _elapsed_steps, prev_step_reward) written by repcritic/e02_common.
snapshot_batch. Restore = the T026 / E02 `restore_multi` procedure (repcritic/t026_branch.py on origin/exp/branch-adv,
same code in repcritic/e02_branch.py on this branch; T026 restore test 12/12), generalised to restore only some rows:
the current full state dict is read, the bank rows are overwritten with the snapshot values, and the merged dict is
written back (non-bank rows get their own values back; checked bit-exact in validate_t044.py).

Categories (privileged labels of privileged/epXXXXXX.npz at decision d; label-only, never in the policy obs).
Only decisions before the first success (no step_success in sim steps [0, 5d)) and 1 <= d <= D_MAX:
  C1 pre-grasp   : phase approach (never grasped, no finger contact), gripper-carrot dist < 0.08 m, fingers open
                   (qpos finger >= 0.03)
  C2 grasped/lift: grasping now, carrot-plate horizontal dist >= 0.05 m, carrot lifted < 0.03 m (vs decision 0)
  C3 carry       : grasping now, carrot-plate horizontal dist >= 0.05 m, carrot lifted >= 0.03 m
  C4 pre-place   : grasping now, carrot-plate horizontal dist < 0.05 m (above the plate, not on target yet)
  C0 = ordinary reset (decision 0 of a fresh train episode id, E2 path). grasp_contact / post_grasp_lost states
  (C5 recovery) and post-success states (C6) are NOT in this run.

usage: python -m vla_residual.reset_bank --build          (CPU; writes $T044_DIR/bank.json)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

SRC = Path(os.environ.get("T044_SRC", "/workspace/stochrl_t017"))
T044_DIR = Path(os.environ.get("T044_DIR", "/workspace/stochrl_t044"))
CATS = ("C1", "C2", "C3", "C4")
NEAR_M = 0.08      # T026 A2_near threshold
OPEN_FINGER = 0.03  # finger qpos (open ~0.037, closed on object ~0.02-0.028)
PLATE_H = 0.05     # carrot-plate horizontal distance: "above the plate"
LIFT_DZ = 0.03     # carrot lifted vs decision 0
D_MAX = 14         # >= 2 decisions left


def categorize(z, ep, d):
    """Category of T017 state (episode arrays z = privileged npz, ep = episodes npz) at decision d, or None."""
    if d < 1 or d > D_MAX or bool(ep["step_success"][: 5 * d].any()) or bool(z["dec_src_on_target"][d]):
        return None
    ph = str(z["dec_phase"][d])
    gn = bool(z["dec_grasping_now"][d])
    h = float(np.linalg.norm(z["dec_carrot_plate_rel"][d, :2]))
    dz = float(z["dec_pos_carrot"][d, 2] - z["dec_pos_carrot"][0, 2])
    if ph == "approach":
        if float(z["dec_gripper_carrot_dist"][d]) < NEAR_M and float(ep["state"][d][6]) >= OPEN_FINGER:
            return "C1"
        return None
    if gn and ph == "transport":
        if h < PLATE_H:
            return "C4"
        return "C3" if dz >= LIFT_DZ else "C2"
    return None


def build():
    train = [int(l.strip().replace("ep", "")) for l in open(SRC / "split_train.txt") if l.strip()]
    states = []
    for e in train:
        z = np.load(SRC / "privileged" / f"ep{e:06d}.npz")
        ep = np.load(SRC / "episodes" / f"ep{e:06d}.npz")
        succ = bool(ep["step_success"].any())
        for d in range(17):
            c = categorize(z, ep, d)
            if c:
                states.append(dict(eid=e, d=d, cat=c, ep_success_once=succ,
                                   gc_dist=round(float(z["dec_gripper_carrot_dist"][d]), 4),
                                   cp_h=round(float(np.linalg.norm(z["dec_carrot_plate_rel"][d, :2])), 4)))
    summ = {}
    for c in CATS:
        s = [x for x in states if x["cat"] == c]
        ds = [x["d"] for x in s]
        summ[c] = dict(n_states=len(s), n_episodes=len({x["eid"] for x in s}),
                       d_mean=round(float(np.mean(ds)), 2) if ds else None,
                       d_hist={int(k): int(v) for k, v in zip(*np.unique(ds, return_counts=True))},
                       logged_ep_success=round(float(np.mean([x["ep_success_once"] for x in s])), 3) if s else None)
    meta = dict(src=str(SRC), split="train", n_train_episodes=len(train), thresholds=dict(
        near_m=NEAR_M, open_finger=OPEN_FINGER, plate_h=PLATE_H, lift_dz=LIFT_DZ, d_max=D_MAX), summary=summ,
        states=states)
    T044_DIR.mkdir(parents=True, exist_ok=True)
    (T044_DIR / "bank.json").write_text(json.dumps(meta))
    print(json.dumps(dict(n=len(states), summary=summ), indent=1))
    return meta


# ---------------------------------------------------------------- runtime
def _tree(fn, x):
    if isinstance(x, dict):
        return {k: _tree(fn, v) for k, v in x.items()}
    if isinstance(x, torch.Tensor):
        return fn(x)
    return x


def _merge(full, parts, ridx):
    """full: tree of [B,...] tensors; parts: list (len(ridx)) of trees of [1,...] tensors -> rows ridx overwritten."""
    if isinstance(full, dict):
        return {k: _merge(full[k], [p[k] for p in parts], ridx) for k in full}
    if isinstance(full, torch.Tensor):
        out = full.clone()
        out[ridx] = torch.cat(parts, 0).to(device=full.device, dtype=full.dtype)
        return out
    return full


class ResetBank:
    """Samples per-group start states; restores rows of a ManiskillEnv (already reset to the matching episode ids)."""

    def __init__(self, path, p_c0, cat_w, seed):
        meta = json.loads(Path(path).read_text())
        self.path = str(path)
        self.src = Path(meta["src"])
        self.by_cat = {c: [s for s in meta["states"] if s["cat"] == c] for c in CATS}
        w = np.asarray([float(cat_w[c]) for c in CATS])
        self.cats = ("C0",) + CATS
        self.probs = np.concatenate([[float(p_c0)], (1.0 - float(p_c0)) * w / w.sum()])
        assert abs(self.probs.sum() - 1) < 1e-9 and all(len(self.by_cat[c]) > 0 for c in CATS if cat_w[c] > 0)
        self.gen = torch.Generator().manual_seed(7919 * int(seed) + 44)  # separate stream: C0 eid draws untouched
        self._cache = {}

    def sample(self, n_groups):
        """-> list of (cat, state dict or None) per group."""
        u = torch.rand(n_groups, generator=self.gen).numpy()
        cum = np.cumsum(self.probs)
        out = []
        for x in u:
            ci = int(min(np.searchsorted(cum, x, side="right"), len(cum) - 1))
            c = self.cats[ci]
            if c == "C0":
                out.append((c, None))
            else:
                pool = self.by_cat[c]
                out.append((c, pool[int(torch.randint(0, len(pool), (1,), generator=self.gen))]))
        return out

    def snap(self, eid, d):
        if eid not in self._cache:
            self._cache[eid] = torch.load(self.src / "snapshots" / f"ep{eid:06d}.pt", weights_only=False)
        return self._cache[eid][d]


def restore_rows(inner, rows, snaps):
    """Overwrite env rows `rows` of ManiskillEnv `inner` with single-env snapshots `snaps` (same order).
    Each row must already be reset to the snapshot's episode id (scene objects / overlay). Returns wrapped obs (all rows)."""
    import repcritic.rc_common as C

    base = inner.env.unwrapped
    dev = inner.device
    assert list(rows) == sorted(set(rows)), "rows must be ascending and unique (ManiSkill reset-mask order)"
    ridx = torch.as_tensor(rows, dtype=torch.long, device=dev)
    snaps_sim = [dict(s["sim"]) for s in snaps]
    ctrl_parts = [s.pop("controller", None) for s in snaps_sim]
    ctrl_full = base.get_state_dict().get("controller", None)

    def cat(objs):
        o0 = objs[0]
        if isinstance(o0, dict):
            return {k: cat([o[k] for o in objs]) for k in o0}
        if isinstance(o0, torch.Tensor):
            return torch.cat(objs, 0).to(dev)
        return o0

    # physx rows only (env_idx -> scene reset mask): other rows' GPU buffers are not rewritten (bit-exact)
    base.set_state_dict(cat(snaps_sim), env_idx=ridx)
    if ctrl_full is not None:  # controller targets are plain tensors: row merge is exact
        base.agent.set_controller_state(_merge(ctrl_full, ctrl_parts, ridx))
    for a in C.TASK_STATE_ATTRS:
        getattr(base, a)[ridx] = torch.cat([s["task"][a] for s in snaps], 0).to(dev, getattr(base, a).dtype)
    for k in snaps[0]["episode_stats"]:
        p0 = snaps[0]["episode_stats"][k]
        v = base.episode_stats.get(k, None)
        v = torch.zeros((base.num_envs, *p0.shape[1:]), dtype=p0.dtype, device=dev) if v is None else v.clone()
        v[ridx] = torch.cat([s["episode_stats"][k] for s in snaps], 0).to(v.device, v.dtype)
        base.episode_stats[k] = v
    base._elapsed_steps[ridx] = torch.cat([s["elapsed"] for s in snaps], 0).to(base._elapsed_steps.device,
                                                                            base._elapsed_steps.dtype)
    inner.prev_step_reward[ridx] = torch.cat([s["prev_rew"] for s in snaps], 0).to(inner.prev_step_reward.device,
                                                                                inner.prev_step_reward.dtype)
    return inner._wrap_obs(base.get_obs())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args()
    if a.build:
        build()
