"""Exact per-oriented-pair logit contributions for frozen incident-only trace models.

Use canonical zero-based locus IDs in the order of the supplied adjacency matrix.
"""
from itertools import islice

import numpy as np
import torch

from .incident import NeighborPairwise, collate_neighbors, pack_neighbors


def _dense_terms(adjacency, pack, packed_contributions):
    """Expand group sums over ordered pairs, including proper isolated diagonals."""
    v, n, upper_i, upper_j, _, multiplicity = pack[:6]
    # The extra pair for distinct isolates occupies a separate last row in the
    # packed graph, even though its representative coordinates coincide.
    count = v * (v + 1) // 2
    row = np.empty((v, v), dtype=np.intp)
    i, j = upper_i[:count], upper_j[:count]
    row[i, j] = row[j, i] = np.arange(count)
    active = np.flatnonzero(adjacency.any(axis=1))
    group = np.full(n, len(active), dtype=np.intp)
    group[active] = np.arange(len(active))
    dense_idx = row[group[:, None], group]
    if len(multiplicity) > count:
        isolated = np.flatnonzero(group == len(active))
        dense_idx[np.ix_(isolated, isolated)] = count
        dense_idx[isolated, isolated] = row[-1, -1]
    return (packed_contributions / multiplicity)[dense_idx]


@torch.inference_mode()
def pair_scores(model, graphs, *, chunk_size=32):
    """Return (bias, signed ordered-pair contributions) for each graph, using one frozen GNN."""
    if model.training or model.norm.training or not model.incident_only:
        raise ValueError("Use the neighbor-only model with frozen batch normalization.")
    output = []
    graph_iter = iter(graphs)
    while chunk := list(islice(graph_iter, chunk_size)):
        arrays = [(np.asarray(ids), np.asarray(a, dtype=bool)) for ids, a in chunk]
        packs = [pack_neighbors(ids, a) for ids, a in arrays]
        bias, terms = model.explain(collate_neighbors(packs))
        values = terms.cpu().double().numpy()
        start = 0
        for (_, adj), pack in zip(arrays, packs):
            end = start + len(pack[5])
            output.append((float(bias), _dense_terms(adj, pack, values[start:end])))
            start = end
        assert start == len(values)
    return output
