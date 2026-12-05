"""T065 run summary: a run resumed from another run's step-27 checkpoint and trained to step 54 (evals 36 / 45 / 54).

Runs t059_metrics.main with TOTAL = --total (eval steps 9 * (resume_step // 9 + 1), train updates resume_step + i + 1,
final_vs_base at step TOTAL, log sigma per checkpoint, clip / |residual| curves), then adds
  final_vs_step27: step-TOTAL once / end vs the ORIGINAL run's step-27 evaluation on the same 128 held-out seeds
                   (paired bootstrap 95% CI, 10000), and
  orig: the original run's eval curve (9 / 18 / 27) and per-update train curve (1..27) from its metrics.json.
usage: python vla_residual/t065_metrics.py --run_dir <RUN_DIR> --rc <rc> --ckpt_dir <ckpt dir> --orig_run_dir <orig run dir>
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t059_metrics as m  # noqa: E402


def eval_by_seed(run_dir, total):
    """{eval step: {seed: row}} over all pieces of a run (last complete 128-seed evaluation per step)."""
    out = {}
    _, ds = m.pieces(run_dir)
    for d in ds:
        ev = defaultdict(list)
        for r in m.rows(d / "eval_episodes.jsonl"):
            ev[(r.get("resume_step", 0), r["eval"])].append(r)
        for (rs, _k), rr in sorted(ev.items()):
            e = {}
            for r in rr:
                e.setdefault(int(r["seed"]), r)
            if len(e) >= 128:
                out[min(total, m.SEG * (rs // m.SEG + 1))] = e
    return out


def paired(a, b):
    seeds = sorted(set(a) & set(b))
    res = dict(n=len(seeds))
    for k in ("success_once", "success_at_end"):
        y = np.array([a[s][k] for s in seeds], float)
        yb = np.array([b[s][k] for s in seeds], float)
        d = y - yb
        res[k] = dict(rate=float(y.mean()), step27=float(yb.mean()), diff=float(d.mean()), ci95=m.pboot(d),
                      wins=int((d > 0).sum()), losses=int((d < 0).sum()))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--rc", type=int, default=0)
    ap.add_argument("--ckpt_dir", default=None)
    ap.add_argument("--orig_run_dir", required=True)
    ap.add_argument("--total", type=int, default=54)
    a = ap.parse_args()
    m.TOTAL = a.total
    sys.argv = [sys.argv[0], "--run_dir", a.run_dir, "--rc", str(a.rc)] + (["--ckpt_dir", a.ckpt_dir] if a.ckpt_dir else [])
    m.main()
    p = Path(a.run_dir) / "metrics.json"
    out = json.loads(p.read_text())
    new = eval_by_seed(a.run_dir, a.total).get(a.total)
    old = eval_by_seed(a.orig_run_dir, 27).get(27)
    out["final_vs_step27"] = paired(new, old) if new and old else None
    om = Path(a.orig_run_dir) / "metrics.json"
    if om.exists():
        o = json.loads(om.read_text())
        out["orig"] = dict(run=Path(a.orig_run_dir).name, evals=o.get("evals"), train=o.get("train"),
                           logstd=o.get("logstd"))
    out["task"] = "T065"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(dict(final_vs_base=out.get("final_vs_base"), final_vs_step27=out["final_vs_step27"])))


if __name__ == "__main__":
    main()
