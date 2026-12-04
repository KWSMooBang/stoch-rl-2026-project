"""T059 run summary over all pieces of one base run (<base>, <base>-r1, ...: crash -> resume from checkpoint).

Eval rows carry resume_step (rt_core, T059); with segments of 9 updates and val_check_interval 9 an evaluation in a
process that resumed from step S happens at step 9 * (S // 9 + 1) (min 27). Per eval step the last complete
(128 seeds) evaluation is kept. Train rows: per process piece, chunks of 64 = updates S+1, S+2, ... (a piece that
crashed mid-update leaves a partial chunk, dropped). -> metrics.json in --run_dir.
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

SEG, TOTAL = 9, 27


def rows(p):
    p = Path(p)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def pieces(run_dir):
    d = Path(run_dir)
    base = re.sub(r"(-r\d+)+$", "", d.name)
    ds = [x for x in d.parent.glob(base + "*") if re.fullmatch(re.escape(base) + r"(-r\d+)*", x.name)]
    if d not in ds:
        ds.append(d)
    return base, sorted(ds, key=lambda x: (x / "t_start").read_text() if (x / "t_start").exists() else "z")


def logstd_curve(ckpt_dir):
    """T060 (C1): mean / min / max actor log std per checkpoint (every 3 updates)."""
    if not ckpt_dir or not Path(ckpt_dir).exists():
        return []
    import torch

    out = []
    for d in sorted(Path(ckpt_dir).glob("global_step_*"), key=lambda x: int(x.name.split("_")[-1])):
        f = d / "actor/model_state_dict/full_weights.pt"
        if not f.exists():
            continue
        ls = torch.load(f, map_location="cpu")["actor_logstd"].float().flatten()
        out.append(dict(step=int(d.name.split("_")[-1]), mean=float(ls.mean()), min=float(ls.min()),
                        max=float(ls.max())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--rc", type=int, default=0)
    ap.add_argument("--ckpt_dir", default=None, help="T060: read actor_logstd of every global_step_* (log sigma curve)")
    a = ap.parse_args()
    base, ds = pieces(a.run_dir)
    evals, train, wall = {}, {}, 0
    for d in ds:
        ev = defaultdict(list)
        for r in rows(d / "eval_episodes.jsonl"):
            ev[(r.get("resume_step", 0), r["eval"])].append(r)
        for (rs, k), rr in sorted(ev.items()):
            e = {}
            for r in rr:
                e.setdefault(r["seed"], r)
            if len(e) < 128:
                continue
            step = min(TOTAL, SEG * (rs // SEG + 1))
            v = list(e.values())
            evals[step] = dict(step=step, n=len(v), once=float(np.mean([r["success_once"] for r in v])),
                               end=float(np.mean([r["success_at_end"] for r in v])),
                               res_abs=float(np.mean([r["res_abs"] for r in v])), piece=d.name)
        by_rs = defaultdict(list)
        for r in rows(d / "train_episodes.jsonl"):
            by_rs[r.get("resume_step", 0)].append(r)
        for rs, tr in by_rs.items():
            for i in range(len(tr) // 64):
                c = tr[i * 64:(i + 1) * 64]
                train[rs + i + 1] = dict(update=rs + i + 1, once=float(np.mean([r["success_once"] for r in c])))
        if (d / "t_start").exists() and (d / "t_end").exists():
            wall += int((d / "t_end").read_text()) - int((d / "t_start").read_text())
    out = dict(rc=a.rc, base=base, pieces=[d.name for d in ds], wall_s_all_pieces=wall,
               gpu_h_all_pieces=round(wall / 3600, 3), evals=[evals[k] for k in sorted(evals)],
               train=[train[k] for k in sorted(train)], logstd=logstd_curve(a.ckpt_dir))
    (Path(a.run_dir) / "metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("rc", "pieces", "gpu_h_all_pieces", "evals")}))


if __name__ == "__main__":
    main()
