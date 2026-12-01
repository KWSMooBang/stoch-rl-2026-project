"""T054: mix-hold GRPO diagnostics -> $RUN_DIR/metrics.json["t054"] (CPU, after training).

train_episodes.jsonl rows (core._mx_row, mix on): score, success_at_end, cost (= (1/16) sum ||tanh u||^2, raw), hsum
(decisions ending in success), nlost, residual sums split pre / post (success_once before the decision) / hold
(success at the previous decision boundary): n_*, z_* (residual z, mm per sim step, alpha_z tanh u_z), zabs_*,
sn_* (||tanh u||), s2_*.
Per update (64 train episodes = 8 groups of 8, same eid):
  train once / end / hold fraction, env steps (5 x dec), score mean, cost term (beta x cost),
  all_equal_score_frac   : groups whose 8 scores are all equal (GRPO advantage 0)
  all_equal_mix_frac     : same on the mix part only (mix_cost: score + beta cost; = all_equal_score_frac for mix)
  all_equal_once_frac    : E2 sparse definition (all-equal success_once), comparable with E2 train logs
  once8_end_split_frac   : among 8/8-once groups, the fraction whose end outcomes differ
Residual: z mean (mm/step) and ||tanh u|| mean, pre vs post (and hold), train (sampled u) and held-out (mean u).
Held-out per eval: once / end, P(end fail | once succ); final eval paired with B0 rep0 (T050, same 128 ids, eval noise
rep 0) -> preservation / recovery once & end (T051 / T032 definitions); E2 s0 final eval with the same pairing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from vla_residual.t048_metrics import GS, PER_UPDATE, jl, mean, summ

RUNS = Path("/outputs/StochRL/runs")
B0 = Path("/outputs/StochRL/t050/b0/rep0/eval_episodes.jsonl")
E2 = RUNS / "t022-grpo-s0"


def mixpart(e):
    return 0.5 * e["success_once"] + 0.5 * e["success_at_end"] + 0.5 * e["hsum"] / 16.0


def res_stats(rows):
    out = {}
    for k in ("pre", "post", "hold"):
        n = sum(r.get("n_" + k, 0) for r in rows)
        out["n_" + k] = n
        out["z_mm_" + k] = sum(r.get("z_" + k, 0) for r in rows) / n if n else None
        out["sn_" + k] = sum(r.get("sn_" + k, 0) for r in rows) / n if n else None
        if k != "hold":
            out["zabs_mm_" + k] = sum(r.get("zabs_" + k, 0) for r in rows) / n if n else None
    return out


def per_update(eps, beta):
    rows = []
    for k in range(len(eps) // PER_UPDATE):
        blk = eps[k * PER_UPDATE:(k + 1) * PER_UPDATE]
        groups = {}
        for e in blk:
            groups.setdefault(e["eid"], []).append(e)
        full = [g for g in groups.values() if len(g) == GS]
        once8 = [g for g in full if all(e["success_once"] for e in g)]
        r = dict(update=k + 1, train_once=mean([e["success_once"] for e in blk]),
                 env_steps=int(sum(5 * e["dec"] for e in blk)), n_groups=len(full))
        if "score" in blk[0]:
            r.update(train_end=mean([e["success_at_end"] for e in blk]),
                     train_hold_frac=mean([e["hsum"] / 16.0 for e in blk]),
                     lost_per_episode=mean([e["nlost"] for e in blk]),
                     score_mean=mean([e["score"] for e in blk]),
                     cost_raw_mean=mean([e["cost"] for e in blk]), cost_term_mean=beta * mean([e["cost"] for e in blk]),
                     all_equal_score_frac=mean([len({e["score"] for e in g}) == 1 for g in full]) if full else None,
                     all_equal_mix_frac=mean([len({mixpart(e) for e in g}) == 1 for g in full]) if full else None,
                     n_once8=len(once8),
                     once8_end_split_frac=mean([len({e["success_at_end"] for e in g}) > 1 for g in once8]) if once8 else None,
                     **{"train_" + a: b for a, b in res_stats(blk).items()})
        r["all_equal_once_frac"] = mean([len({e["success_once"] for e in g}) == 1 for g in full]) if full else None
        rows.append(r)
    return rows


def pair(res, base):
    """preservation / recovery of res vs base on shared eids (T032 / T051)."""
    b = {r["eid"]: r for r in base}
    out = {}
    for key, nm in (("success_once", "once"), ("success_at_end", "end")):
        sb = [(b[r["eid"]][key], r[key]) for r in res if r["eid"] in b]
        bs = [y for x, y in sb if x]
        bf = [y for x, y in sb if not x]
        out["preservation_" + nm] = mean(bs) if bs else None
        out["recovery_" + nm] = mean(bf) if bf else None
        out["n_base_succ_" + nm] = len(bs)
    out["n_paired"] = len([r for r in res if r["eid"] in b])
    return out


def heldout_one(rows):
    once = [r for r in rows if r["success_once"]]
    d = dict(n=len(rows), once=mean([r["success_once"] for r in rows]), end=mean([r["success_at_end"] for r in rows]),
             p_endfail_given_once=mean([not r["success_at_end"] for r in once]) if once else None)
    if "n_pre" in rows[0]:
        d.update(res_stats(rows))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    a = ap.parse_args()
    rd = Path(a.run_dir)
    ov = (rd / "t022_overrides.txt").read_text() if (rd / "t022_overrides.txt").exists() else ""
    beta = 0.0
    for ln in ov.splitlines():
        if ln.startswith("env.train.vla_residual.mix_beta="):
            beta = float(ln.split("=", 1)[1])
    eps = jl(rd / "train_episodes.jsonl") if (rd / "train_episodes.jsonl").exists() else []
    ev = jl(rd / "eval_episodes.jsonl") if (rd / "eval_episodes.jsonl").exists() else []
    pu = per_update(eps, beta)
    keys = ["train_once", "train_end", "train_hold_frac", "score_mean", "cost_term_mean", "all_equal_score_frac",
            "all_equal_mix_frac", "all_equal_once_frac", "once8_end_split_frac", "env_steps", "lost_per_episode",
            "train_z_mm_pre", "train_z_mm_post", "train_sn_pre", "train_sn_post"]
    e2_pu = per_update(jl(E2 / "train_episodes.jsonl"), 0.0) if (E2 / "train_episodes.jsonl").exists() else []
    held = {}
    for k in sorted({r["eval"] for r in ev}):
        held[str(k)] = heldout_one([r for r in ev if r["eval"] == k])
    b0 = jl(B0) if B0.exists() else []
    final = None
    if ev:
        last = [r for r in ev if r["eval"] == max(r_["eval"] for r_ in ev)]
        final = dict(heldout_one(last), vs_b0_rep0=pair(last, b0))
    e2_final = None
    if (E2 / "eval_episodes.jsonl").exists():
        e2ev = jl(E2 / "eval_episodes.jsonl")
        last = [r for r in e2ev if r["eval"] == max(r_["eval"] for r_ in e2ev)]
        e2_final = dict(heldout_one(last), vs_b0_rep0=pair(last, b0))
    t054 = dict(
        beta=beta, per_update=pu, summary={k: summ(pu, k) for k in keys},
        env_steps_per_update=dict(mean=mean([r["env_steps"] for r in pu]) if pu else None,
                                  e2_mean=mean([r["env_steps"] for r in e2_pu]) if e2_pu else None),
        e2_reference=dict(all_equal_once_frac=summ(e2_pu, "all_equal_once_frac"), train_once=summ(e2_pu, "train_once"),
                          final=e2_final),
        heldout=held, final=final, b0_rep0=heldout_one(b0) if b0 else None,
        criteria=dict(keep_candidate_if="once >= 0.72 and end >= 0.66 (E2 s0 0.742/0.625 + 0.035)",
                      keep=bool(final and final["once"] >= 0.72 and final["end"] >= 0.66) if final else None),
    )
    mf = rd / "metrics.json"
    m = json.loads(mf.read_text()) if mf.exists() else {}
    m["t054"] = t054
    mf.write_text(json.dumps(m, indent=1, default=float))
    print(json.dumps(dict(summary=t054["summary"], final=final, env_steps=t054["env_steps_per_update"]), indent=1,
                     default=float))


if __name__ == "__main__":
    main()
