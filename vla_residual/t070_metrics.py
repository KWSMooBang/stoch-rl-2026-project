"""T070 run summary: t059_metrics.main with TOTAL = --total (30), i.e. the held-out evaluation of a process that
resumed from step S is labelled step min(30, 9 * (S // 9 + 1)) -> resume 27 (train 27 -> 30) and eval-only of a
step-30 checkpoint (RT_RESUME_STEP=30) are both "step 30"; final_vs_base is the step-30 eval vs the T059 base.
usage: python vla_residual/t070_metrics.py --run_dir <RUN_DIR> --rc <rc> [--ckpt_dir <ckpt dir>] [--total 30]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t059_metrics as m  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--rc", type=int, default=0)
    ap.add_argument("--ckpt_dir", default=None)
    ap.add_argument("--total", type=int, default=30)
    a = ap.parse_args()
    m.TOTAL = a.total
    sys.argv = [sys.argv[0], "--run_dir", a.run_dir, "--rc", str(a.rc)] + (["--ckpt_dir", a.ckpt_dir] if a.ckpt_dir else [])
    m.main()
    p = Path(a.run_dir) / "metrics.json"
    out = json.loads(p.read_text())
    out["task"] = "T070"
    out["total"] = a.total
    fe = Path(a.run_dir) / "final_eval_rlinf.json"
    if fe.exists():
        out["final_eval_rlinf"] = json.loads(fe.read_text())
    p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
