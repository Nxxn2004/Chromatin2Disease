"""Shared helpers for the transfer experiments: per-trace upper-triangle distance vectors for each split (cached).

Split keys: 'rep1', 'rep2', 'rep3' = load_dataset(0, 37, 238.0, test_replicate=key); 's0', 's1', 's2' = random
split seed 0/1/2. Distances are stored as float16 nm (NaN where the trace lacks a segment) in cache/<key>.npz.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # load_dataset reads cache/chr6_traces.pt relative to the repo root

from chromatin2disease.graphs import SPLITS, load_dataset  # noqa: E402
from chromatin2disease.train import evaluate  # noqa: E402

N = 73
IU = np.triu_indices(N, 1)
SEP = (IU[1] - IU[0]).astype(np.int64)          # genomic separation (segments) of each of the 2,628 pairs
REPS = ("rep1", "rep2", "rep3")


def split_args(key):
    return (int(key[1:]), 37, 238.0, None) if key.startswith("s") else (0, 37, 238.0, key)


def dist_vectors(graphs, scale):
    out = np.full((len(graphs), len(IU[0])), np.nan, dtype=np.float32)
    for k, g in enumerate(graphs):
        b, p = g.bin.numpy(), g.pos.numpy().astype(np.float64) * scale
        D = np.full((N, N), np.nan)
        D[np.ix_(b, b)] = np.linalg.norm(p[:, None] - p[None], axis=-1)
        out[k] = D[IU]
    return out


def load(key):
    """{split: dict(d=(n, 2628) float32 nm with NaN, meta=DataFrame, y=labels)}, plus info dict(scale=...)."""
    path = HERE / "cache" / f"{key}.npz"
    if not path.exists():
        data, info = load_dataset(*split_args(key))
        save = {"scale": np.array(info["scale"])}
        for s in SPLITS:
            graphs, meta = data[s]
            save[f"{s}_d"] = dist_vectors(graphs, info["scale"]).astype(np.float16)
            meta[["label", "replicate", "pair", "trace", "n_nodes"]].to_csv(HERE / "cache" / f"{key}_{s}_meta.csv", index=False)
        np.savez(path, **save)
    z = np.load(path)
    out = {}
    for s in SPLITS:
        meta = pd.read_csv(HERE / "cache" / f"{key}_{s}_meta.csv")
        out[s] = dict(d=z[f"{s}_d"].astype(np.float32), meta=meta, y=meta.label.to_numpy())
    return out, dict(scale=float(z["scale"]))


if __name__ == "__main__":
    for key in sys.argv[1:]:
        d, info = load(key)
        print(key, info, {s: d[s]["d"].shape for s in SPLITS})


def axis_vectors(graphs, scale):
    """Upper-triangle in-plane (xy) distances and |dz| in nm, microscope frame (graphs are not rotated at load)."""
    dxy = np.full((len(graphs), len(IU[0])), np.nan, dtype=np.float32)
    dz = np.full_like(dxy, np.nan)
    for k, g in enumerate(graphs):
        b, p = g.bin.numpy(), g.pos.numpy().astype(np.float64) * scale
        A, Z = np.full((N, N), np.nan), np.full((N, N), np.nan)
        A[np.ix_(b, b)] = np.linalg.norm(p[:, None, :2] - p[None, :, :2], axis=-1)
        Z[np.ix_(b, b)] = np.abs(p[:, None, 2] - p[None, :, 2])
        dxy[k], dz[k] = A[IU], Z[IU]
    return dxy, dz


def load_axes(key):
    """{split: (dxy, dz)} float32 nm with NaN, cached in cache/<key>_axes.npz."""
    path = HERE / "cache" / f"{key}_axes.npz"
    if not path.exists():
        data, info = load_dataset(*split_args(key))
        save = {}
        for s in SPLITS:
            save[f"{s}_dxy"], save[f"{s}_dz"] = (v.astype(np.float16) for v in axis_vectors(data[s][0], info["scale"]))
        np.savez(path, **save)
    z = np.load(path)
    return {s: (z[f"{s}_dxy"].astype(np.float32), z[f"{s}_dz"].astype(np.float32)) for s in SPLITS}
