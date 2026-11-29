"""T050: $RUN_DIR/metrics.json for the final residual GRPO/PPO runs.

Starts from the T022 make_metrics.py output (run.sh already wrote metrics.json: train/eval curves, VRAM, env steps)
and adds / replaces:
- B0 = T050 re-measurement (final_eval.py, no checkpoint, 128 held-out ids x pi0.5 noise rep 0/1) in $B0_DIR.
  eval_curve point at env_steps 0 and paired_vs_b0 of the in-training evals use B0 rep 0 (same noise as in-training eval).
- final_256: last checkpoint (global_step_66), 128 ids x rep 0/1; success_once / success_at_end, per rep, paired
  difference vs B0 over the same 256 (eid, rep) pairs, 95% CI by cluster bootstrap over the 128 episode ids.
- aulc_once / aulc_end: trapezoid over env steps of the held-out curve (B0 point at 0 .. eval at update 66) / final steps.
- train_per_update: training-rollout success per update (64 episodes each), GRPO zero-advantage group fraction
  (groups of 8 with all-equal outcome), env steps.
"""
import argparse
import json
import os

import numpy as np

N_UPD_EPS = 64  # 2 rollout epochs x 32 envs, each env one episode per rollout epoch


def jl(path):
    if not os.path.exists(path):
        return []
    return [json.loads(x) for x in open(path) if x.strip()]


def load_reps(d, reps=(0, 1)):
    out = {}
    for r in reps:
        rows = jl(os.path.join(d, f"rep{r}", "eval_episodes.jsonl"))
        for x in rows:
            out[(x["eid"], r)] = x
    return out


def boot_ci(d, eids, n_boot=4000, seed=0):
    """d: dict eid -> list of per-(eid,rep) differences. Cluster bootstrap over eids of the mean difference."""
    rng = np.random.default_rng(seed)
    e = np.array(eids)
    sums = np.array([np.sum(d[k]) for k in e], float)
    cnts = np.array([len(d[k]) for k in e], float)
    bs = []
    for _ in range(n_boot):
        ix = rng.integers(0, len(e), len(e))
        bs.append(sums[ix].sum() / cnts[ix].sum())
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def paired_cluster(pol, b0, key):
    common = sorted(set(pol) & set(b0))
    by = {}
    for k in common:
        by.setdefault(k[0], []).append(float(pol[k][key]) - float(b0[k][key]))
    diffs = [v for k in common for v in [float(pol[k][key]) - float(b0[k][key])]]
    if not diffs:
        return None
    eids = sorted(by)
    return dict(diff=float(np.mean(diffs)), ci95=boot_ci(by, eids), n=len(diffs), n_eids=len(eids),
                wins=int(sum(x > 0 for x in diffs)), losses=int(sum(x < 0 for x in diffs)))


def paired_simple(a, b, n_boot=2000, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return dict(diff=float(d.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                n=int(len(d)), wins=int((d > 0).sum()), losses=int((d < 0).sum()))


def summarize(rows):
    if not rows:
        return None
    s = dict(success_once=float(np.mean([r["success_once"] for r in rows.values()])),
             success_at_end=float(np.mean([r["success_at_end"] for r in rows.values()])), n=len(rows))
    for r in sorted({k[1] for k in rows}):
        sub = [v for k, v in rows.items() if k[1] == r]
        s[f"rep{r}"] = dict(success_once=float(np.mean([x["success_once"] for x in sub])),
                            success_at_end=float(np.mean([x["success_at_end"] for x in sub])), n=len(sub))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--algo", required=True)
    ap.add_argument("--b0_dir", required=True)
    ap.add_argument("--rc", type=int, default=0)
    ap.add_argument("--final_rc", type=int, default=0)
    a = ap.parse_args()
    mp = os.path.join(a.run_dir, "metrics.json")
    m = json.load(open(mp)) if os.path.exists(mp) else {}
    m["task"] = "T050"
    m["return_code"], m["final_eval_return_code"] = a.rc, a.final_rc

    b0 = load_reps(a.b0_dir)
    b0_r0 = {k[0]: v for k, v in b0.items() if k[1] == 0}
    m["b0_256"] = summarize(b0)
    m["b0_dir"] = a.b0_dir

    # ---- in-training eval curve (re-based on T050 B0 rep 0)
    ev = jl(os.path.join(a.run_dir, "eval_episodes.jsonl"))
    tr = jl(os.path.join(a.run_dir, "train_episodes.jsonl"))
    t0 = float(open(os.path.join(a.run_dir, "t_start")).read()) if os.path.exists(os.path.join(a.run_dir, "t_start")) else 0.0
    tr_wall = np.array([r["wall"] for r in tr]) if tr else np.zeros(0)
    tr_steps = np.cumsum([5 * r["dec"] for r in tr]) if tr else np.zeros(0)
    val = 11
    curve = []
    if b0_r0:
        curve.append(dict(eval=-1, update=0, env_steps=0, wall_s=0.0,
                          success_once=float(np.mean([e["success_once"] for e in b0_r0.values()])),
                          success_at_end=float(np.mean([e["success_at_end"] for e in b0_r0.values()])),
                          n=len(b0_r0), note="T050 B0 rep 0 (final_eval.py, no checkpoint)"))
    for k in sorted({r["eval"] for r in ev}):
        rows = {r["eid"]: r for r in ev if r["eval"] == k}
        wend = max(r["wall"] for r in rows.values())
        n_done = int((tr_wall <= wend).sum()) if len(tr_wall) else 0
        pt = dict(eval=k, update=val * (k + 1), env_steps=int(tr_steps[n_done - 1]) if n_done else 0,
                  train_episodes_done=n_done, wall_s=round(wend - t0, 1),
                  success_once=float(np.mean([r["success_once"] for r in rows.values()])),
                  success_at_end=float(np.mean([r["success_at_end"] for r in rows.values()])), n=len(rows))
        common = sorted(set(rows) & set(b0_r0))
        if common:
            pt["paired_vs_b0_once"] = paired_simple([rows[e]["success_once"] for e in common], [b0_r0[e]["success_once"] for e in common])
            pt["paired_vs_b0_end"] = paired_simple([rows[e]["success_at_end"] for e in common], [b0_r0[e]["success_at_end"] for e in common])
        curve.append(pt)
    m["eval_curve"] = curve
    m["aulc_once"] = m["aulc_end"] = None
    if len(curve) >= 2 and curve[-1]["env_steps"] > 0:
        xs = np.array([c["env_steps"] for c in curve], float)
        m["aulc_once"] = float(np.trapz([c["success_once"] for c in curve], xs) / xs[-1])
        m["aulc_end"] = float(np.trapz([c["success_at_end"] for c in curve], xs) / xs[-1])
    m["aulc_note"] = "trapezoid of held-out success over env steps, B0 rep0 point at 0 .. last in-training eval, / last env steps"

    # ---- final 256 (last checkpoint, rep 0/1)
    fin = load_reps(os.path.join(a.run_dir, "final"))
    f = summarize(fin)
    if f:
        f["paired_vs_b0_once"] = paired_cluster(fin, b0, "success_once")
        f["paired_vs_b0_end"] = paired_cluster(fin, b0, "success_at_end")
        f["ci_note"] = "paired over (eid, rep); 95% CI = cluster bootstrap over the 128 eids (4000 resamples)"
        last = [c for c in curve if c["eval"] >= 0]
        if last:  # consistency: final rep0 vs the in-training eval of the same checkpoint (same ids, same noise)
            lr = {r["eid"]: r for r in ev if r["eval"] == last[-1]["eval"]}
            r0 = {k[0]: v for k, v in fin.items() if k[1] == 0}
            com = sorted(set(lr) & set(r0))
            f["rep0_vs_intrain_last"] = dict(
                update=last[-1]["update"], n=len(com),
                agree_once=float(np.mean([lr[e]["success_once"] == r0[e]["success_once"] for e in com])) if com else None,
                agree_end=float(np.mean([lr[e]["success_at_end"] == r0[e]["success_at_end"] for e in com])) if com else None)
        f["episodes"] = [dict(eid=k[0], rep=k[1], success_once=v["success_once"], success_at_end=v["success_at_end"])
                         for k, v in sorted(fin.items())]
    m["final_256"] = f
    if f:
        m["heldout_success_once"], m["heldout_success_at_end"], m["heldout_n"] = f["success_once"], f["success_at_end"], f["n"]
        m["paired_vs_b0_once"], m["paired_vs_b0_end"] = f["paired_vs_b0_once"], f["paired_vs_b0_end"]
        m["final_note"] = "headline = final_256 (last checkpoint, 128 ids x noise rep 0/1); not best-of-curve"
    for k in ("final_eval_episodes", "best_heldout_success_once", "b0_success_once", "shaping"):
        m.pop(k, None)

    # ---- training per update
    per = []
    steps = 0
    for u in range(len(tr) // N_UPD_EPS):
        rows = tr[u * N_UPD_EPS:(u + 1) * N_UPD_EPS]
        steps += 5 * sum(r["dec"] for r in rows)
        g = {}
        for r in rows:
            g.setdefault(r["eid"], []).append(bool(r["success_once"]))
        pt = dict(update=u + 1, env_steps=steps, train_success=float(np.mean([r["success_once"] for r in rows])))
        if a.algo == "grpo":
            groups = [v for v in g.values() if len(v) == 8]
            pt["zero_adv_group_frac"] = float(np.mean([len(set(v)) == 1 for v in groups])) if groups else None
            pt["n_groups"] = len(groups)
        per.append(pt)
    m["train_per_update"] = per
    if a.algo == "grpo" and per:
        z = [p["zero_adv_group_frac"] for p in per if p.get("zero_adv_group_frac") is not None]
        m["zero_adv_group_frac_mean"] = float(np.mean(z)) if z else None
        thirds = np.array_split(np.array(z), 3) if z else []
        m["zero_adv_group_frac_by_third"] = [float(t.mean()) for t in thirds if len(t)]
    m["train_success_by_third"] = [float(np.mean([p["train_success"] for p in t])) for t in np.array_split(np.array(per, dtype=object), 3) if len(t)] if per else []
    m["train_updates"] = len(per)
    for fn in ("t_final_start", "t_final_end"):
        p = os.path.join(a.run_dir, fn)
        m[fn] = float(open(p).read()) if os.path.exists(p) else None
    if m.get("t_final_start") and m.get("t_final_end"):
        m["final_eval_time_s"] = m["t_final_end"] - m["t_final_start"]
    with open(mp, "w") as fo:
        json.dump(m, fo, indent=1)
    print(json.dumps({k: v for k, v in m.items() if k not in ("eval_curve", "train_curve", "train_per_update")
                      and not (isinstance(v, dict) and "episodes" in v)}, indent=1, default=str))
    if f:
        print(json.dumps({k: v for k, v in f.items() if k != "episodes"}, indent=1))


if __name__ == "__main__":
    main()
