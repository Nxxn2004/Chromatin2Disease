"""Auditor re-run: executes finetune.main() unchanged but writes run dirs and results.jsonl under verify/."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import finetune  # noqa: E402

finetune.HERE = HERE
finetune.main()
