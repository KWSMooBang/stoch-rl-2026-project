"""T075 part 2: did every RoboTwin GRPO group (G rollouts) really start from the same initial scene?

  CUDA_VISIBLE_DEVICES= /workspace/data0/t058/venv/bin/python -I analysis/t075_seed_groups.py --out /outputs/StochRL/t075

Read-only on run dirs. No GPU, no simulator.

Mechanism (RoboTwin robotwin/envs/vector_env.py SubEnv.reset): each sub-env reset calls task.setup_demo(seed=s); if the
scene is unstable (UnStableError) it logs
  "RoboTwin SubEnv <i> reset error with seed <s>, ... trying new seed: <s+1>"
and retries with s+1, s+2, ... The whole retry loop runs under the vector env's global_lock, so one sub-env's retry
chain is contiguous in stdout. setup_demo seeds np.random with the trial seed and the scene code uses only np.random
(checked: no python `random` / torch RNG in envs/), so the scene is a function of the trial seed.
The logged `seed` in train_episodes.jsonl is the REQUESTED seed (rt_core._draw_seeds), not the trial seed that was used.

Method: per process segment (stdout split at "[t0xx] segment k: resume_step=R"), parse the warnings into retry chains
(consecutive warnings of the same SubEnv whose seed increases by 1; actual seed = last failed seed + 1). Train chains
(requested seed < 1e8; held-out eval seeds are 100100xxx) are matched in order to the run's train groups (G consecutive
lines of train_episodes.jsonl with that resume_step; each block must carry one requested seed). A group is matched to
the chains that start at its requested seed, at most G of them, greedily in log order. A sub-env reset without a
warning used the requested seed. A group is MIXED if its G resets did not all end on the same actual seed, MOVED if
all G moved to the same other seed (still a shared initial state).
Every train chain must be consumed (asserted, except chains of segments that logged no train episodes, i.e. crashed).
"""
import argparse
import collections
import json
import os
import re

RUNS = "/outputs/StochRL/runs"
EVAL_SEED_MIN = 10 ** 8
WARN = re.compile(r"RoboTwin SubEnv (\d+) reset error with seed (\d+),.*trying new seed: (\d+)")
SEG = re.compile(r"^\[t0\d\d\] segment \d+: resume_step=(\d+)")

# run -> ordered pieces; a piece = run dir. Later pieces override earlier updates (resumed runs).
RUNS_GRPO = {
    # pi0.5 adjust_bottle, log sigma -1.5, G=8 (main GRPO seeds); updates 1-27 + T065 28-54 (T070 eval used its step 30)
    "pi05-grpo-s0": ["t059-adjust_bottle-grpo-s0", "t065-grpo-s0-u54"],
    "pi05-grpo-s1": ["t060-grpo-s1", "t065-grpo-s1-u54"],
    "pi05-grpo-s2": ["t060-grpo-s2", "t065-grpo-s2-u54"],
    "sig25-s0": ["t060-grpo-sig25-s0", "t070-grpo-sig25-s0-u30"],
    "sig25-s1": ["t062-grpo-sig25-s1", "t070-grpo-sig25-s1-u30"],
    "sig05-s0": ["t060-grpo-sig05-s0", "t070-grpo-sig05-s0-u30"],
    "sig05-s1": ["t062-grpo-sig05-s1", "t062-grpo-sig05-s1-r1", "t070-grpo-sig05-s1-u30"],
    "alpha05-s0": ["t062-grpo-alpha05-s0", "t070-grpo-alpha05-s0-u30"],
    "alpha2-s0": ["t062-grpo-alpha2-s0", "t062-grpo-alpha2-s0-r1", "t070-grpo-alpha2-s0-u30"],
    "g4-s0": ["t067-grpo-g4-s0", "t070-grpo-g4-s0-u30"],
    "g16-s0": ["t067-grpo-g16-s0", "t070-grpo-g16-s0-u30"],
    # extra (not in the task list): pi0 base GRPO seeds
    "pi0-grpo-s0": ["t063-pi0-grpo-s0", "t071-pi0-grpo-s0-u30"],
    "pi0-grpo-s1": ["t069-pi0-grpo-s1", "t071-pi0-grpo-s1-u30"],
    "pi0-grpo-s2": ["t069-pi0-grpo-s2", "t071-pi0-grpo-s2-u30"],
}
GROUP_OF = {"main": ["pi05-grpo-s0", "pi05-grpo-s1", "pi05-grpo-s2"],
            "sigma": ["sig25-s0", "sig25-s1", "sig05-s0", "sig05-s1"],
            "alpha": ["alpha05-s0", "alpha2-s0"], "G": ["g4-s0", "g16-s0"],
            "pi0 (extra)": ["pi0-grpo-s0", "pi0-grpo-s1", "pi0-grpo-s2"]}


def jl(p):
    return [json.loads(x) for x in open(p) if x.strip()] if os.path.exists(p) else []


def group_size(rdir):
    g = 8
    for f in sorted(os.listdir(rdir)):
        if f.startswith("t059_overrides_seg") or f.startswith("t070_overrides"):
            for line in open(os.path.join(rdir, f)):
                m = re.match(r"env\.train\.vla_residual\.seed_group=(\d+)", line.strip())
                if m:
                    g = int(m.group(1))
    return g


def segments_chains(rdir):
    """-> {resume_step: [chain dicts in log order]} (train and eval chains)."""
    segs, cur, last = {}, None, None
    for line in open(os.path.join(rdir, "stdout.log"), errors="ignore"):
        m = SEG.match(line)
        if m:
            cur = int(m.group(1))
            segs.setdefault(cur, [])
            last = None
            continue
        m = WARN.search(line)
        if not m:
            continue
        assert cur is not None, rdir
        sub, s, nxt = int(m.group(1)), int(m.group(2)), int(m.group(3))
        assert nxt == s + 1
        ch = segs[cur]
        if last is not None and last["sub"] == sub and last["end"] == s:  # same retry loop continues
            last["end"] = s + 1
            last["n_fail"] += 1
        else:
            last = dict(sub=sub, start=s, end=s + 1, n_fail=1)
            ch.append(last)
    return segs


def analyse_piece(rdir, G):
    T = jl(os.path.join(rdir, "train_episodes.jsonl"))
    by_rs = collections.OrderedDict()
    for t in T:
        by_rs.setdefault(t.get("resume_step", 0), []).append(t)
    chains = segments_chains(rdir)
    out, unmatched_crashed = {}, 0
    for rs, ch in chains.items():
        tr = [c for c in ch if c["start"] < EVAL_SEED_MIN]
        if rs not in by_rs:  # crashed segment without logged train episodes
            unmatched_crashed += len(tr)
            continue
        eps = by_rs[rs]
        assert len(eps) % 64 == 0 and len(eps) % G == 0, (rdir, rs, len(eps))
        groups = []
        for b in range(len(eps) // G):
            blk = eps[b * G:(b + 1) * G]
            seeds = {e["seed"] for e in blk}
            assert len(seeds) == 1, (rdir, rs, b, seeds)
            groups.append(dict(update=rs + (b * G) // 64 + 1, seed=blk[0]["seed"], chains=[],
                               once=[bool(e["success_once"]) for e in blk]))
        k = 0
        for g in groups:
            while k < len(tr) and tr[k]["start"] == g["seed"] and len(g["chains"]) < G:
                g["chains"].append(tr[k])
                k += 1
        assert k == len(tr), (rdir, rs, "unconsumed train chains", tr[k:k + 3])
        for g in groups:
            act = collections.Counter(c["end"] for c in g["chains"])
            act[g["seed"]] += G - len(g["chains"])
            act = {s: n for s, n in act.items() if n}
            g.update(actual=act, n_moved=len(g["chains"]), mixed=len(act) > 1,
                     moved_all=(len(act) == 1 and g["seed"] not in act),
                     informative=0 < sum(g["once"]) < G)
            del g["chains"]
        out[rs] = groups
    return out, unmatched_crashed


def analyse_run(pieces):
    by_update, crashed, G = {}, 0, None
    for p in pieces:
        rdir = os.path.join(RUNS, p)
        G = group_size(rdir)
        segs, c = analyse_piece(rdir, G)
        crashed += c
        for rs, groups in segs.items():
            ups = collections.defaultdict(list)
            for g in groups:
                ups[g["update"]].append(dict(g, piece=p))
            by_update.update(ups)  # later pieces override (resumed run)
    return {u: by_update[u] for u in sorted(by_update)}, crashed, G


def eval_scene_map(pieces):
    """Held-out eval seeds are reseeded the same way. requested -> actual scene seed, checked consistent over every
    eval of every listed piece (the eval wrapper resets 4 different seeds at once; each chain starts at its seed)."""
    req = None
    seen = collections.defaultdict(set)
    occ = collections.Counter()
    n_evals = 0
    for p in pieces:
        rdir = os.path.join(RUNS, p)
        E = jl(os.path.join(rdir, "eval_episodes.jsonl"))
        if not E:
            continue
        r = sorted({e["seed"] for e in E})
        assert req is None or r == req, p
        req = r
        n_evals += len({(e.get("resume_step"), e.get("eval")) for e in E})
        for ch in segments_chains(rdir).values():
            for c in ch:
                if c["start"] >= EVAL_SEED_MIN:
                    seen[c["start"]].add(c["end"])
                    occ[c["start"]] += 1
    mp = {s: (sorted(seen[s]) if s in seen else [s]) for s in req}
    incons = {s: v for s, v in mp.items() if len(v) > 1}
    actual = collections.Counter(v[0] for v in mp.values())
    # every moved seed must be moved in every scanned eval (stability is deterministic in the seed)
    # (100100003 appears twice per eval: the eval wrapper also resets the first 4 eval seeds once before the logged
    # eval episodes, so a multiple of n_evals is expected)
    occ_ok = all(occ[s] % n_evals == 0 for s in seen)
    return dict(n_requested=len(req), n_evals_scanned=n_evals, moved_in_every_eval=occ_ok,
                occurrences_per_moved_seed=sorted(set(occ.values())), n_moved=sum(s in seen for s in req),
                n_distinct_actual=len(actual), n_inconsistent=len(incons),
                shared_scenes={str(a): [s for s in req if mp[s][0] == a] for a, n in actual.items() if n > 1},
                moved={str(s): mp[s] for s in req if s in seen})


def summarise(groups):
    n = len(groups)
    mixed = [g for g in groups if g["mixed"]]
    return dict(n_groups=n, n_moved_any=sum(g["n_moved"] > 0 for g in groups),
                n_moved_all_same=sum(g["moved_all"] for g in groups), n_mixed=len(mixed),
                frac_mixed=len(mixed) / n if n else None,
                n_mixed_informative=sum(g["informative"] for g in mixed))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/outputs/StochRL/t075")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = dict(task="T075", method=__doc__.strip(), runs={}, by_family={})
    allg = []
    for name, pieces in RUNS_GRPO.items():
        ups, crashed, G = analyse_run(pieces)
        gs = [g for u in ups for g in ups[u]]
        allg += [(name, g) for g in gs]
        upd30 = [g for u in ups if u <= 30 for g in ups[u]]
        res["runs"][name] = dict(
            pieces=pieces, G=G, updates=[min(ups), max(ups)], crashed_segment_train_chains=crashed,
            all_updates=summarise(gs), updates_1_30=summarise(upd30),
            per_update={str(u): dict(summarise(ups[u]), moved=[dict(seed=g["seed"], actual=g["actual"])
                                                                for g in ups[u] if g["n_moved"]])
                        for u in ups},
            mixed_groups=[dict(update=g["update"], piece=g["piece"], seed=g["seed"], actual=g["actual"])
                          for g in gs if g["mixed"]])
        s = res["runs"][name]["updates_1_30"]
        print(f"{name:14s} G={G:2d} upd {min(ups)}-{max(ups)} groups(1-30)={s['n_groups']:4d} "
              f"moved={s['n_moved_any']:3d} moved_all_same={s['n_moved_all_same']:3d} mixed={s['n_mixed']} "
              f"crashed_chains={crashed}")
    for fam, names in GROUP_OF.items():
        res["by_family"][fam] = dict(
            updates_1_30=summarise([g for n_, g in allg if n_ in names and g["update"] <= 30]),
            all_updates=summarise([g for n_, g in allg if n_ in names]))
    res["heldout_eval_scenes"] = eval_scene_map(sorted({p for ps in RUNS_GRPO.values() for p in ps}))
    e = res["heldout_eval_scenes"]
    print(f"held-out eval: {e['n_requested']} requested seeds -> {e['n_distinct_actual']} distinct scenes, "
          f"{e['n_moved']} moved, inconsistent={e['n_inconsistent']}, in every eval={e['moved_in_every_eval']} "
          f"{e['occurrences_per_moved_seed']} / {e['n_evals_scanned']} evals")
    res["total_updates_1_30"] = summarise([g for _, g in allg if g["update"] <= 30])
    res["total_all"] = summarise([g for _, g in allg])
    print("total 1-30", res["total_updates_1_30"])
    print("total all ", res["total_all"])
    json.dump(res, open(os.path.join(a.out, "seed_groups.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
