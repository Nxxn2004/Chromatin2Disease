"""Auditor wrapper: run.py / combine.py with experiments/geometry/verify/ as HERE (fresh feature cache, runs, results)."""
import sys
from pathlib import Path

V = Path(__file__).resolve().parent
sys.path.insert(0, str(V.parent))
import common  # noqa: E402

common.HERE = V
mod = sys.argv.pop(1)
if mod == "run":
    import run
    run.main()
else:
    import combine
    combine.main()
