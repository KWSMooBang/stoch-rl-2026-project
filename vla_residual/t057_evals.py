"""T057: per-evaluation success of a run dir's eval_episodes.jsonl, paired with T022 B0 (val/b0.json) on the same ids."""
import json
import sys

b0 = {e["eid"]: e for e in json.load(open("/outputs/StochRL/t022/val/b0.json"))["episodes"]}
for d in sys.argv[1:]:
    rows = [json.loads(l) for l in open(f"{d}/eval_episodes.jsonl")]
    for ev in sorted(set(r["eval"] for r in rows)):
        rr = [r for r in rows if r["eval"] == ev]
        n = len(rr)
        s = sum(r["success_once"] for r in rr) / n
        se = sum(r["success_at_end"] for r in rr) / n
        sb = sum(b0[r["eid"]]["success_once"] for r in rr) / n
        w = sum(r["success_once"] and not b0[r["eid"]]["success_once"] for r in rr)
        l = sum(b0[r["eid"]]["success_once"] and not r["success_once"] for r in rr)
        print(f"{d} eval {ev}: n={n} once={s:.3f} end={se:.3f} | B0 same ids {sb:.3f} wins {w} losses {l}")
