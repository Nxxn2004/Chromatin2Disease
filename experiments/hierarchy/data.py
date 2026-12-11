"""Dense 73-slot tensors per split from the repo's matched graphs (cached in experiments/hierarchy/cache/).

Per trace: geo (73, F) standardised invariant node features (chromatin2disease.features, train-only stats; 0 in empty
slots), mask (73,) present segments, D (73, 73) pairwise 3D distances in nm (0 where a segment is absent), plus the
meta frame (row format of the package runs' *_predictions.csv minus logit).
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from chromatin2disease.features import add_geometry  # noqa: E402
from chromatin2disease.graphs import SPLITS, load_dataset  # noqa: E402

N = 73
CACHE = Path(__file__).resolve().parent / "cache"


def dense(graphs, scale):
    F = graphs[0].geo.shape[1]
    X, M, D = np.zeros((len(graphs), N, F), np.float32), np.zeros((len(graphs), N), bool), np.zeros((len(graphs), N, N), np.float32)
    for k, g in enumerate(graphs):
        b, p = g.bin.numpy(), g.pos.numpy().astype(np.float64) * scale
        X[k, b], M[k, b] = g.geo.numpy(), True
        D[k][np.ix_(b, b)] = np.linalg.norm(p[:, None] - p[None], axis=-1)
    return dict(geo=torch.tensor(X), mask=torch.tensor(M), D=torch.tensor(D), y=torch.tensor([float(g.y) for g in graphs]))


def load(seed=0, test_replicate=None):
    tag = f"rep_{test_replicate}" if test_replicate else f"s{seed}"
    path = CACHE / f"{tag}.pt"
    if path.exists():
        return torch.load(path, weights_only=False)
    import os
    cwd = os.getcwd()
    os.chdir(ROOT)  # load_dataset caches parsed traces under ./cache
    try:
        data, info = load_dataset(seed, 37, 238.0, test_replicate=test_replicate)
    finally:
        os.chdir(cwd)
    add_geometry(data, info, 238.0)
    out = {k: dict(dense(data[k][0], info["scale"]), meta=data[k][1]) for k in SPLITS}
    out["scale"] = float(info["scale"])
    CACHE.mkdir(exist_ok=True)
    torch.save(out, path)
    return out
