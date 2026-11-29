"""T050 pre-check: first update of a T050 smoke run vs the existing run of the same algo/seed.
Compares (a) the first update's 64 training episodes (eid, success_once, decisions) and
(b) step-0 tensorboard scalars (env/*, train/*). PhysX / pi0.5 run-to-run nondeterminism (~2% of decisions,
T029 memo) means exact equality is not guaranteed; identical eids and near-identical outcomes are the check.
usage: t050_first_update.py <old_run_dir> <new_run_dir>"""
import glob
import json
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def jl(p):
    return [json.loads(x) for x in open(p) if x.strip()]


def tb(d):
    f = sorted(glob.glob(f"{d}/rlinf_logs/tensorboard/events*"))[0]
    e = EventAccumulator(f, size_guidance={"scalars": 0})
    e.Reload()
    out = {}
    for t in e.Tags()["scalars"]:
        if t.startswith(("env/", "train/")):
            ev = sorted(e.Scalars(t), key=lambda s: s.step)
            if ev:
                out[t] = (ev[0].step, ev[0].value)
    return out


def main():
    old, new = sys.argv[1], sys.argv[2]
    a, b = jl(f"{old}/train_episodes.jsonl")[:64], jl(f"{new}/train_episodes.jsonl")[:64]
    key = lambda r: (r["eid"], r["success_once"], r["dec"])
    sa, sb = sorted(map(key, a)), sorted(map(key, b))
    res = dict(n_old=len(a), n_new=len(b),
               same_eid_multiset=sorted(r["eid"] for r in a) == sorted(r["eid"] for r in b),
               identical_episode_multiset=sa == sb,
               success_old=sum(r["success_once"] for r in a), success_new=sum(r["success_once"] for r in b),
               decisions_old=sum(r["dec"] for r in a), decisions_new=sum(r["dec"] for r in b))
    ta, tb_ = tb(old), tb(new)
    res["tb_step0"] = {k: dict(old=ta[k][1], new=tb_[k][1], step=(ta[k][0], tb_[k][0])) for k in sorted(set(ta) & set(tb_))}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
