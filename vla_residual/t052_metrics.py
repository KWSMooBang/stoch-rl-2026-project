"""T052: distance-progress diagnostics -> $RUN_DIR/metrics.json["t052"] (CPU, after training).

train_episodes.jsonl rows carry the progress tracker (core._dp_row): p0, pT (p of the episode's last active state:
s_T for failures, the success state for successes), pmax / pmean over the active decision-boundary states, gT (grasp
at that state), xyT (carrot within the plate xy flag), gever, dxyT, dtcpT; GRPO rows also "score"
(1 | 0.5 pT); PPO PBRS rows also shp_sum / shp_abs / phi0 / r_end (T024 fields).
Per update (64 train episodes; GRPO = 8 groups of 8):
  train_once, dec_to_success, pT_mean (all / failures), fail_score median / p25 / p75 (= 0.5 pT of failures),
  zero_adv_frac (GRPO: all-equal score in a group), zero_adv_frac_sparse (all-equal success = E2 definition),
  hacking: hold_over_plate_frac = failures with gT and xyT (grasped, over the plate, not a success) / failures,
  fail_grasp_T_frac, fail_gever_frac; PPO: shaping sum / |shaping| per episode, success-step shaped reward.
Held-out (eval_episodes.jsonl rows with dist_log; 16 decisions, no termination, pT = state after decision 16):
  per evaluation once / end, failure (once false) pT median, end-failures holding over the plate.
summary: mean / first9 / last9 / slope per update.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from vla_residual.t048_metrics import GS, PER_UPDATE, jl, mean, summ


def q(x, p):
    return float(np.percentile(x, p)) if len(x) else None


def dist(x):
    x = np.asarray(x, float)
    if not len(x):
        return None
    return dict(n=int(len(x)), mean=float(x.mean()), p10=q(x, 10), p25=q(x, 25), median=q(x, 50), p75=q(x, 75),
                p90=q(x, 90), iqr=q(x, 75) - q(x, 25), hist_0_0p5_by_0p05=np.histogram(x, bins=10, range=(0, 0.5))[0].tolist())


def per_update(eps, grpo):
    rows = []
    for k in range(len(eps) // PER_UPDATE):
        blk = eps[k * PER_UPDATE:(k + 1) * PER_UPDATE]
        fail = [e for e in blk if not e["success_once"]]
        succ = [e for e in blk if e["success_once"]]
        fs = [0.5 * e["pT"] for e in fail]
        r = dict(update=k + 1, train_once=mean([e["success_once"] for e in blk]),
                 dec_to_success=mean([e["dec"] for e in succ]), pT_mean=mean([e["pT"] for e in blk]),
                 pT_mean_fail=mean([e["pT"] for e in fail]), pmax_mean_fail=mean([e["pmax"] for e in fail]),
                 p0_mean=mean([e["p0"] for e in blk]), fail_n=len(fail),
                 fail_score_median=q(fs, 50), fail_score_p25=q(fs, 25), fail_score_p75=q(fs, 75),
                 hold_over_plate_frac=mean([e["gT"] and e["xyT"] for e in fail]) if fail else None,
                 fail_grasp_T_frac=mean([e["gT"] for e in fail]) if fail else None,
                 fail_gever_frac=mean([e["gever"] for e in fail]) if fail else None,
                 fail_dxyT_median=q([e["dxyT"] for e in fail], 50))
        if grpo:
            groups = {}
            for e in blk:
                groups.setdefault(e["eid"], []).append(e)
            full = [g for g in groups.values() if len(g) == GS]
            r.update(n_groups=len(full),
                     zero_adv_frac=mean([float(np.std([e["score"] for e in g])) == 0.0 for g in full]) if full else None,
                     zero_adv_frac_sparse=mean([len({e["success_once"] for e in g}) == 1 for g in full]) if full else None,
                     score_mean=mean([e["score"] for e in blk]))
        if "shp_sum" in blk[0]:
            r.update(shp_sum_mean=mean([e["shp_sum"] for e in blk]), shp_abs_mean=mean([e["shp_abs"] for e in blk]),
                     shp_sum_mean_fail=mean([e["shp_sum"] for e in fail]),
                     shp_sum_mean_success=mean([e["shp_sum"] for e in succ]),
                     success_step_reward_mean=mean([e["r_end"] for e in succ]))
        rows.append(r)
    return rows


def heldout(ev):
    out = []
    for k in sorted({r["eval"] for r in ev}):
        rows = [r for r in ev if r["eval"] == k]
        if "pT" not in rows[0]:
            continue
        f1 = [r for r in rows if not r["success_once"]]
        f2 = [r for r in rows if not r["success_at_end"]]
        out.append(dict(eval=k, n=len(rows), once=mean([r["success_once"] for r in rows]),
                        end=mean([r["success_at_end"] for r in rows]), fail_once_n=len(f1),
                        fail_once_pT_median=q([r["pT"] for r in f1], 50),
                        fail_once_pT_mean=mean([r["pT"] for r in f1]),
                        fail_once_hold_over_plate_frac=mean([r["gT"] and r["xyT"] for r in f1]) if f1 else None,
                        fail_end_hold_over_plate_frac=mean([r["gT"] and r["xyT"] for r in f2]) if f2 else None,
                        success_once_pT_mean=mean([r["pT"] for r in rows if r["success_once"]])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    a = ap.parse_args()
    rd = Path(a.run_dir)
    eps = [e for e in jl(rd / "train_episodes.jsonl") if "pT" in e]
    grpo = bool(eps) and "score" in eps[0]
    pu = per_update(eps, grpo)
    keys = [k for k in (pu[0] if pu else {}) if k not in ("update", "n_groups", "fail_n")]
    fail = [e for e in eps if not e["success_once"]]
    n3 = len(eps) // 3
    t052 = dict(kind="grpo_dist_final" if grpo else "ppo_pbrs_dist", per_update=pu,
                summary={k: summ(pu, k) for k in keys},
                train_fail_score_all=dist([0.5 * e["pT"] for e in fail]),
                train_fail_score_first_last_third=dict(
                    first=dist([0.5 * e["pT"] for e in eps[:n3] if not e["success_once"]]),
                    last=dist([0.5 * e["pT"] for e in eps[-n3:] if not e["success_once"]])) if n3 else None,
                heldout=heldout(jl(rd / "eval_episodes.jsonl")), definition=__doc__)
    mf = rd / "metrics.json"
    m = json.loads(mf.read_text()) if mf.exists() else {}
    m["t052"] = t052
    mf.write_text(json.dumps(m, indent=1))
    print(json.dumps(dict(summary=t052["summary"], heldout=t052["heldout"]), indent=1))


if __name__ == "__main__":
    main()
