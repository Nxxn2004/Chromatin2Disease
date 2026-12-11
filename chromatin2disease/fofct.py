"""Reader for the 4DN FOF-CT core tables of CTCF chr6: one row per spot (Spot_ID, Trace_ID, X, Y, Z, Chrom, Start, End,
[Cell_ID]).

Comment lines may be quoted or end in commas, so they are skipped by content, and trailing commas are dropped.
Coordinates are in nm here, although the headers say micron.
"""
import pandas as pd


def read_core_table(path):
    with open(path) as f:
        rows = [line.strip().rstrip(",").split(",") for line in f
                if line.strip() and not line.lstrip('"').startswith("#")]
    df = pd.DataFrame([[r[1], r[2], r[3], r[4], r[6], r[7]] for r in rows],
                      columns=["trace_id", "x", "y", "z", "start", "end"])
    return df.astype({"x": float, "y": float, "z": float, "start": int, "end": int})
