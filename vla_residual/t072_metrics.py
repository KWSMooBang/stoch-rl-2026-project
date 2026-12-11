"""T072: t059_metrics.py with TOTAL = 30 (run_t072.sh continuations resume at 27, evaluate at 30; the stock TOTAL = 27
would label that eval as step 27). Same output (<run_dir>/metrics.json, read into results.tsv by t072_offrun.sh)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t059_metrics as m  # noqa: E402

m.TOTAL = int(__import__("os").environ.get("T072_TOTAL", "30"))

if __name__ == "__main__":
    m.main()
