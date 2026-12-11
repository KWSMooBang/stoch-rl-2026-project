"""T071: t059_metrics.py with TOTAL = 30 (the eval of a process resumed from step 27 is at step 30, not 27).
usage: python vla_residual/t071_metrics.py --run_dir <dir> --rc <rc> --ckpt_dir <ckpt dir>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t059_metrics as m  # noqa: E402

m.TOTAL = 30

if __name__ == "__main__":
    m.main()
