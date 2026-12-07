"""T067 run summary: GRPO group-size sweep (G episodes per group, 64 / G initial states per update, 27 updates).

Runs t059_metrics.main (eval curve 9/18/27, per-update train success / clip / |residual|, log sigma per checkpoint,
final_vs_base), then adds
  vs_base_by_step: once / end vs the T059 base held-out 128 at every eval step (paired bootstrap 95% CI)
  vs_g8_by_step:   once / end vs t059-adjust_bottle-grpo-s0 (G = 8, same seed) at the same eval step
  signal:          per update, fraction of GRPO groups whose outcomes are not all equal, from the actor's
                   grpo_groups.jsonl (rlinf_ext VR_GRPO_LOG) and, as a cross-check, from train_episodes.jsonl
                   (64 rows / update, G consecutive rows = one group); seed_consistent = groups whose G rows share
                   one initial state (must be 1.0)
  ref_g8_signal:   the same episode-based signal curve for the G = 8 reference run
usage: python vla_residual/t067_metrics.py --run_dir <RUN_DIR> --rc <rc> --ckpt_dir <ckpt dir> --group_size <G>
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t059_metrics as m  # noqa: E402
from t065_metrics import eval_by_seed  # noqa: E402

REF_G8 = "/outputs/StochRL/runs/t059-adjust_bottle-grpo-s0"


def paired(a, b):
    seeds = sorted(set(a) & set(b))
    res = dict(n=len(seeds))
    for k in ("success_once", "success_at_end"):
        y = np.array([a[s][k] for s in seeds], float)
        yb = np.array([b[s][k] for s in seeds], float)
        d = y - yb
        res[k] = dict(rate=float(y.mean()), ref=float(yb.mean()), diff=float(d.mean()), ci95=m.pboot(d),
                      wins=int((d > 0).sum()), losses=int((d < 0).sum()))
    return res


def episode_signal(run_dir, g):
    """{update: dict(frac_signal, seed_consistent, n_groups)} from train_episodes.jsonl of all pieces."""
    out = {}
    _, ds = m.pieces(run_dir)
    for d in ds:
        by_rs = defaultdict(list)
        for r in m.rows(d / "train_episodes.jsonl"):
            by_rs[r.get("resume_step", 0)].append(r)
        for rs, tr in by_rs.items():
            for i in range(len(tr) // 64):
                c = tr[i * 64:(i + 1) * 64]
                grp = [c[j:j + g] for j in range(0, 64, g)]
                out[rs + i + 1] = dict(
                    update=rs + i + 1, n_groups=len(grp),
                    frac_signal=float(np.mean([len({x["success_once"] for x in q}) > 1 for q in grp])),
                    seed_consistent=float(np.mean([len({x["seed"] for x in q}) == 1 for q in grp])),
                    n_states_distinct=len({q[0]["seed"] for q in grp}))
    return out


def actor_signal(run_dir):
    """{update: row} from grpo_groups.jsonl (one row per advantage computation = per update)."""
    out = {}
    _, ds = m.pieces(run_dir)
    for d in ds:
        for r in m.rows(d / "grpo_groups.jsonl"):
            u = int(r.get("resume_step", 0)) + int(r["call"])
            sc = np.array(r["scores"], float)
            out[u] = dict(update=u, group_size=r["group_size"], n_groups=r["n_groups"],
                          frac_signal=r["frac_signal"], score_mean=r["score_mean"],
                          group_mean_hist=np.round(sc.mean(1), 4).tolist())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--rc", type=int, default=0)
    ap.add_argument("--ckpt_dir", default=None)
    ap.add_argument("--group_size", type=int, required=True)
    ap.add_argument("--ref_g8", default=REF_G8)
    a = ap.parse_args()
    sys.argv = [sys.argv[0], "--run_dir", a.run_dir, "--rc", str(a.rc)] + (["--ckpt_dir", a.ckpt_dir] if a.ckpt_dir else [])
    m.main()
    p = Path(a.run_dir) / "metrics.json"
    out = json.loads(p.read_text())
    ev = eval_by_seed(a.run_dir, m.TOTAL)
    base = {}
    for r in m.rows(m.BASE_EVAL):
        base.setdefault(int(r["seed"]), r)
    ref = eval_by_seed(a.ref_g8, m.TOTAL) if Path(a.ref_g8).exists() else {}
    out["vs_base_by_step"] = {str(s): paired(ev[s], base) for s in sorted(ev)} if base else None
    out["vs_g8_by_step"] = {str(s): paired(ev[s], ref[s]) for s in sorted(ev) if s in ref}
    es, acs = episode_signal(a.run_dir, a.group_size), actor_signal(a.run_dir)
    sig = []
    for u in sorted(set(es) | set(acs)):
        row = dict(update=u)
        if u in acs:
            row.update(actor=acs[u])
        if u in es:
            row.update(episodes=es[u])
        sig.append(row)
    out["signal"] = sig
    fr = [r["actor"]["frac_signal"] for r in sig if "actor" in r]
    out["signal_mean"] = float(np.mean(fr)) if fr else None
    if Path(a.ref_g8).exists():
        rs = episode_signal(a.ref_g8, 8)
        out["ref_g8_signal"] = [rs[k] for k in sorted(rs)]
        out["ref_g8_signal_mean"] = float(np.mean([v["frac_signal"] for v in rs.values()])) if rs else None
        rm = Path(a.ref_g8) / "metrics.json"
        if rm.exists():
            o = json.loads(rm.read_text())
            out["ref_g8"] = dict(run=Path(a.ref_g8).name, evals=o.get("evals"), train=o.get("train"),
                                 logstd=o.get("logstd"))
    out["task"] = "T067"
    out["group_size"] = a.group_size
    out["states_per_update"] = 64 // a.group_size
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(dict(group_size=a.group_size, signal_mean=out["signal_mean"],
                          vs_base_by_step=out["vs_base_by_step"], vs_g8_by_step=out["vs_g8_by_step"])))


if __name__ == "__main__":
    main()
