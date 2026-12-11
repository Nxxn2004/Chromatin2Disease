"""Auditor re-run: same hybrid.py code, but all caches/outputs/results go under experiments/hybrid/verify/ (from scratch)."""
import sys
from pathlib import Path
V = Path(__file__).resolve().parent
sys.path.insert(0, str(V.parent))
import common, hybrid
common.HERE = V
hybrid.HERE = V
hybrid.main()
