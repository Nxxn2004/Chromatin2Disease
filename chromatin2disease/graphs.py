"""CTCF chr6 traces -> visibility-matched PyTorch Geometric graphs, one per trace.

Follows the controls of the interpretable-model project so that which loci the microscope
detected cannot reveal the label:

Loci      the 73 chr6 segments imaged in all six files (50.59-52.75 Mb, 30 kb apart). Traces with fewer than
          ``min_loci`` (37, half the locus) detected segments are dropped. Coordinates are used as deposited (nm).
Split     stratified 70/15/15 by condition x replicate, or test = one held-out replicate and val = 15% of the
          others. Done before matching, so no pair crosses splits.
Matching  within each split and replicate, untreated and auxin traces are paired by a Hungarian assignment that
          maximises first the number of pairs sharing >= ``min_loci`` segments, then the total overlap. Both traces of
          a pair are cut to their shared segments; unpaired traces are dropped. The two classes therefore have the
          same multiset of node sets: a classifier on detected segments alone scores ROC-AUC 0.5 exactly.
Nodes     the shared segments. x = genomic position in the locus (0-1), pos = centred xyz / scale (rotated
          randomly during training), bin = locus index 0-72. scale = median radius of gyration of the training traces.
Edges     both directions, contacts only: 3D distance < ``contact_nm`` (238 nm, Hafner et al. 2023) between segments
          that are not neighbours on the locus grid (|i - j| > 1). A trace may have no edges.

Parsed traces are cached in ``cache/chr6_traces.pt``; delete it after changing ``read_traces``.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data

from .fofct import read_core_table
from .sources import chr6_sources

SPLITS = ("train", "val", "test")


def read_traces(sources):
    """(meta, starts, xyz): one row per trace; xyz is (traces, loci, 3) in nm with NaN where not detected."""
    tables = [read_core_table(p) for p in sources.path]
    starts = sorted(set.intersection(*(set(t.start) for t in tables)))
    col = {s: i for i, s in enumerate(starts)}
    meta, xyz = [], []
    for src, t in zip(sources.itertuples(), tables):
        t = t[t.start.isin(col)]
        for trace_id, g in t.groupby("trace_id", sort=False):
            a = np.full((len(starts), 3), np.nan)
            a[g.start.map(col).to_numpy()] = g[["x", "y", "z"]].to_numpy()
            xyz.append(a)
            meta.append(dict(label=src.label, label_name=src.label_name, replicate=src.replicate, file=src.file,
                             trace_id=trace_id))
    return pd.DataFrame(meta), np.array(starts), np.array(xyz)


def split(meta, seed=0, test_replicate=None):
    """Trace indices: stratified 70/15/15 by condition x replicate, or test = ``test_replicate`` and val = 15% of the rest."""
    idx, strat = np.arange(len(meta)), (meta.label.astype(str) + "|" + meta.replicate).to_numpy()
    if test_replicate is None:
        rest, test = train_test_split(idx, test_size=0.15, stratify=strat, random_state=seed)
    else:
        assert test_replicate in set(meta.replicate), test_replicate
        test, rest = idx[meta.replicate == test_replicate], idx[meta.replicate != test_replicate]
    train, val = train_test_split(rest, test_size=0.15 / (0.85 if test_replicate is None else 1),
                                  stratify=strat[rest], random_state=seed)
    return np.sort(train), np.sort(val), np.sort(test)


def match(idx, meta, masks, min_loci):
    """Pair untreated with auxin traces of the same replicate. Returns [(untreated, auxin, shared mask)]."""
    pairs = []
    for rep in sorted(meta.replicate.iloc[idx].unique()):
        sub = idx[(meta.replicate.iloc[idx] == rep).to_numpy()]
        ctrl, trt = sub[meta.label.iloc[sub].to_numpy() == 0], sub[meta.label.iloc[sub].to_numpy() == 1]
        overlap = masks[ctrl].astype(np.int64) @ masks[trt].T.astype(np.int64)
        priority = masks.shape[1] * min(len(ctrl), len(trt)) + 1  # any eligible pair outweighs all overlap
        rows, cols = linear_sum_assignment((overlap >= min_loci) * priority + overlap, maximize=True)
        for a, b in zip(ctrl[rows], trt[cols]):
            shared = masks[a] & masks[b]
            if shared.sum() >= min_loci:
                pairs.append((a, b, shared))
    return pairs


def to_graph(xyz, loci, n_loci, label, scale, contact_nm):
    """One trace restricted to ``loci`` (sorted locus indices) -> Data."""
    centred = xyz - xyz.mean(0)
    dist = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    i, j = np.nonzero((dist < contact_nm) & (np.abs(loci[:, None] - loci[None]) > 1))
    return Data(x=torch.tensor(loci[:, None] / (n_loci - 1), dtype=torch.float),
                pos=torch.tensor(centred / scale, dtype=torch.float),
                bin=torch.tensor(loci),
                edge_index=torch.tensor(np.stack([i, j])),
                y=torch.tensor([float(label)]))


def radius_of_gyration(xyz):
    return np.sqrt(((xyz - xyz.mean(0)) ** 2).sum(1).mean())


def build(meta, starts, xyz, seed=0, min_loci=37, contact_nm=238.0, test_replicate=None):
    """{split: (graphs, graph meta)} plus info. Graph meta has one row per graph: its trace, pair, label, replicate."""
    masks = ~np.isnan(xyz[..., 0])
    keep = np.flatnonzero(masks.sum(1) >= min_loci)
    meta, xyz, masks = meta.iloc[keep].reset_index(drop=True), xyz[keep], masks[keep]
    parts = dict(zip(SPLITS, split(meta, seed, test_replicate)))
    scale = np.median([radius_of_gyration(xyz[t][masks[t]]) for t in parts["train"]])
    out, offset = {}, 0
    for name, idx in parts.items():
        graphs, rows = [], []
        for p, (a, b, shared) in enumerate(match(idx, meta, masks, min_loci)):
            loci = np.flatnonzero(shared)
            for t in (a, b):
                graphs.append(to_graph(xyz[t][shared], loci, len(starts), meta.label.iat[t], scale, contact_nm))
                rows.append(dict(meta.iloc[t], trace=t, pair=offset + p, n_nodes=len(loci)))
        offset += len(graphs) // 2
        out[name] = (graphs, pd.DataFrame(rows))
        print(f"{name}: {len(idx)} traces -> {len(graphs) // 2} pairs, mean {np.mean([r['n_nodes'] for r in rows]):.1f} "
              f"shared loci, mean {np.mean([g.num_edges / 2 for g in graphs]):.0f} contacts")
    return out, dict(starts=starts, scale=scale, n_traces=len(meta), traces=meta)


def load_dataset(seed=0, min_loci=37, contact_nm=238.0, test_replicate=None, cache="cache"):
    """Matched chr6 graphs per split (see module docstring); parsed traces are cached on disk."""
    path = Path(cache) / "chr6_traces.pt"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        torch.save(read_traces(chr6_sources()), path)
    meta, starts, xyz = torch.load(path, weights_only=False)
    return build(meta, starts, xyz, seed, min_loci, contact_nm, test_replicate)
