"""Data files: CTCF chr6 (Hoxa).

ctcf  Hafner et al. 2023: label 1 = CTCF-AID + auxin (CTCF degraded), 0 = untreated.

The manifest ``metadata/ctcf_manifest.tsv`` has one row per 4DN file. Files live at
``data/<replicate>_<condition>.csv`` (e.g. ``data/rep1_untreated.csv``); fetch them with ``scripts/download_data.sh``.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def chr6_sources():
    """Manifest rows of the six CTCF chr6 core tables (3 replicates x untreated / auxin), plus their paths."""
    m = pd.read_csv(ROOT / "metadata" / "ctcf_manifest.tsv", sep="\t", dtype={"replicate": str})
    m = m[(m.file_type == "core") & (m.region == "chr6")]
    m = m.assign(path=[str(ROOT / "data" / f"{r.replicate}_{r.condition}.csv")
                       for r in m.itertuples()])
    missing = [p for p in m.path if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} files missing, e.g. {missing[0]}; run scripts/download_data.sh ctcf")
    return m.sort_values(["replicate", "label"]).reset_index(drop=True)
