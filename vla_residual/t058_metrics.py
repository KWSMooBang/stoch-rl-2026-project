"""T058 run summary: held-out eval once / end per evaluation, train success per ~update, wall time -> metrics.json."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def rows(p):
    p = Path(p)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--rc", type=int, default=0)
    a = ap.parse_args()
    d = Path(a.run_dir)
    ev = defaultdict(list)
    for r in rows(d / "eval_episodes.jsonl"):
        ev[r["eval"]].append(r)
    evals = []
    for k in sorted(ev):
        e = {}
        for r in ev[k]:  # one row per seed (first occurrence: the 128 held-out seeds)
            e.setdefault(r["seed"], r)
        rs = list(e.values())
        evals.append(dict(eval=k, n=len(rs), once=float(np.mean([r["success_once"] for r in rs])),
                          end=float(np.mean([r["success_at_end"] for r in rs])),
                          res_abs=float(np.mean([r["res_abs"] for r in rs]))))
    tr = rows(d / "train_episodes.jsonl")
    chunks = [tr[i:i + 64] for i in range(0, len(tr), 64)]
    train = [dict(i=i, n=len(c), once=float(np.mean([r["success_once"] for r in c]))) for i, c in enumerate(chunks)]
    wall = None
    if (d / "t_start").exists() and (d / "t_end").exists():
        wall = int((d / "t_end").read_text()) - int((d / "t_start").read_text())
    out = dict(rc=a.rc, wall_s=wall, gpu_h=None if wall is None else round(wall / 3600, 3), evals=evals,
               train_per64=train, n_train_episodes=len(tr))
    json.dump(out, open(d / "metrics.json", "w"), indent=1)
    print(json.dumps(dict(rc=a.rc, wall_s=wall, evals=evals, n_train=len(tr))))


if __name__ == "__main__":
    main()
