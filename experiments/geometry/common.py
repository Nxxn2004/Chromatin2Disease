"""Shared helpers for experiments/geometry: thread limits, dataset + features + edges, cached per split seed.

Per graph we attach (all computed from that trace's own coordinates; nothing is fitted except train-only z-scores):
  g.geo        the repo's 75 standardised rotation-invariant node features (chromatin2disease.features.add_geometry)
  g.e238_index directed edges with 3D distance < 238 nm and |bin_i - bin_j| > 1, united with chain edges (1 and 2
               steps in present-node order). Distances are recomputed from pos by the model.
Cache: experiments/geometry/cache/data_seed{seed}.pt (regenerable; delete to rebuild).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
import time
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from chromatin2disease.features import add_geometry  # noqa: E402
from chromatin2disease.graphs import SPLITS, load_dataset  # noqa: E402

RADIUS = 238
KEYS = ("geo", f"e{RADIUS}_index")


def edges(P, b, R):
    n = len(b)
    D = np.linalg.norm(P[:, None] - P[None], axis=-1)
    A = (D < R) & (np.abs(b[:, None] - b[None]) > 1)
    idx = np.arange(n)
    for s in (1, 2):
        A[idx[:-s], idx[s:]] = True
        A[idx[s:], idx[:-s]] = True
    i, j = np.nonzero(A)
    return torch.tensor(np.stack([j, i]))  # source j -> target i


def load(seed, rep=None):
    """data {split: (graphs, meta)}, info. Graphs carry geo and e238_index."""
    cache = HERE / "cache" / (f"data_{rep}.pt" if rep else f"data_seed{seed}.pt")
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        data, info = load_dataset(seed, 37, 238.0, test_replicate=rep)
    finally:
        os.chdir(cwd)
    if cache.exists():
        saved = torch.load(cache, weights_only=False)
        for k in SPLITS:
            for g, d in zip(data[k][0], saved[k]):
                for key in KEYS:
                    setattr(g, key, d[key])
        info["n_geo"] = saved["n_geo"]
    else:
        t = time.time()
        info["n_geo"] = add_geometry(data, info, 238.0)
        for k in SPLITS:
            for g in data[k][0]:
                P, b = g.pos.numpy().astype(np.float64) * info["scale"], g.bin.numpy()
                setattr(g, f"e{RADIUS}_index", edges(P, b, RADIUS))
        torch.save({"n_geo": info["n_geo"], **{k: [{key: getattr(g, key) for key in KEYS} for g in data[k][0]]
                                                 for k in SPLITS}}, cache)
        print(f"featurised in {time.time() - t:.0f}s", flush=True)
    return data, info
