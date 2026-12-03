"""T057: train-episode success by wall-clock window (relative to run start) for T022 off-policy runs."""
import json
import sys

for run in sys.argv[1:] or ["t022-sac-s0", "t022-crossq-s0", "t022-dagger-s0"]:
    d = f"/outputs/StochRL/runs/{run}"
    try:
        t0 = float(open(f"{d}/t_start").read())
        eps = [json.loads(l) for l in open(f"{d}/train_episodes.jsonl")]
    except FileNotFoundError as e:
        print(run, "missing", e)
        continue
    print(run, "n", len(eps))
    W = 100
    for i in range(0, len(eps), W):
        ch = eps[i:i + W]
        s = sum(e["success_once"] for e in ch) / len(ch)
        dec = sum(e["dec"] for e in ch) / len(ch)
        print(f"  ep {i:5d}-{i + len(ch):5d} t={ch[0]['wall'] - t0:7.0f}s succ={s:.3f} mean_dec={dec:.1f}")
