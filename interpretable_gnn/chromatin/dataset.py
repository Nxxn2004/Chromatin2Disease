"""Trace splits, within-run matching, binary graphs and same-condition bags."""
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.model_selection import train_test_split

from .io import CONTACT_THRESHOLD_NM, LOCUS_COUNT, MIN_NODES, SOURCE_FILES, load_traces
import torch
from .incident import pack_neighbors


def source_paths(directory):
    """Map each accession to its CSV, preserving the checkpoint's original run order."""
    directory = Path(directory)
    paths = {name: directory / name for _, _, name in SOURCE_FILES}
    if all(p.is_file() for p in paths.values()):
        return paths
    manifest = directory.parent / "metadata" / "ctcf_manifest.tsv"
    if manifest.is_file():
        with manifest.open(newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                key = row["file"] + ".csv"
                if key in paths and not paths[key].is_file():
                    paths[key] = directory / f"{row['replicate']}_{row['condition']}.csv"
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing chr6 source files in {directory}: {', '.join(missing)}")
    return paths


def read_dataset(directory):
    paths = source_paths(directory)
    labels, runs, coordinates = [], [], []
    for label, run, filename in SOURCE_FILES:
        for mask, xyz in load_traces(paths[filename]):
            ids = np.flatnonzero(mask)
            if len(ids) >= MIN_NODES:
                labels.append(label)
                runs.append(run)
                coordinates.append((ids, np.asarray([xyz[i] for i in ids])))
    return np.asarray(labels), np.asarray(runs), coordinates


def split_traces(labels, runs):
    strata = [f"{label}_{run}" for label, run in zip(labels, runs)]
    train, rest = train_test_split(np.arange(len(labels)), test_size=.30,
                                   random_state=224, stratify=strata)
    validation, test = train_test_split(rest, test_size=.50, random_state=224,
                                        stratify=np.asarray(strata)[rest])
    return train, validation, test


def training_partitions(train, labels, runs):
    fit, stop, calibrate = [], [], []
    for run in np.unique(runs[train]):
        for label in (0, 1):
            indices = np.sort(train[(runs[train] == run) & (labels[train] == label)])
            rng = np.random.default_rng([20261206, int(run), label])
            shuffled = rng.permutation(indices)
            n_cal, n_stop = round(.20 * len(indices)), round(.10 * len(indices))
            calibrate.extend(shuffled[:n_cal])
            stop.extend(shuffled[n_cal:n_cal + n_stop])
            fit.extend(shuffled[n_cal + n_stop:])
    return tuple(np.sort(values) for values in (fit, stop, calibrate))


def adjacency_for(coordinates, trace, shared):
    """Return a simple nonadjacent contact graph in sorted shared-locus order."""
    ids, xyz = coordinates[trace]
    positions = np.searchsorted(ids, shared)
    assert np.array_equal(ids[positions], shared)
    distance = cdist(xyz[positions], xyz[positions])
    adjacency = (distance < CONTACT_THRESHOLD_NM) & (abs(shared[:, None] - shared) > 1)
    return adjacency


def match_graphs(indices, labels, runs, coordinates, *, masks_only=False):
    """Maximize eligible pairs, then total overlap. Balance visibility before scoring."""
    masks = np.zeros((len(indices), LOCUS_COUNT), dtype=np.int32)
    for row, trace in enumerate(indices):
        masks[row, coordinates[trace][0]] = 1
    pairs, pair_runs, graphs = [], [], {}
    for run in np.unique(runs[indices]):
        control = np.flatnonzero((runs[indices] == run) & (labels[indices] == 0))
        treated = np.flatnonzero((runs[indices] == run) & (labels[indices] == 1))
        overlap = masks[control] @ masks[treated].T
        priority = LOCUS_COUNT * min(len(control), len(treated)) + 1
        score = (overlap >= MIN_NODES) * priority + overlap
        left, right = linear_sum_assignment(score, maximize=True)
        for a, b in zip(control[left], treated[right]):
            shared = np.flatnonzero(masks[a] & masks[b])
            if len(shared) >= MIN_NODES:
                pair = (indices[a], indices[b])
                pairs.append(pair)
                pair_runs.append(run)
                for trace in pair:
                    graphs[trace] = shared if masks_only else pack_neighbors(shared, adjacency_for(coordinates, trace, shared))
    return np.asarray(pairs), np.asarray(pair_runs), graphs


def make_bags(pairs, pair_runs, size, seed):
    """Dimensions are counterpart bag pair, condition, trace."""
    rng = np.random.default_rng(seed)
    groups = []
    for run in np.unique(pair_runs):
        indices = rng.permutation(np.flatnonzero(pair_runs == run))
        usable = len(indices) // size * size
        groups.extend(indices[:usable].reshape(-1, size))
    return pairs[np.asarray(groups, dtype=int).reshape(-1, size)].transpose(0, 2, 1)


def pyg_trace(ids, adjacency):
    """Materialize a matched graph for inspection in PyG; targets and labels stay separate."""
    from torch_geometric.data import Data

    directed_edges = torch.from_numpy(np.vstack(np.nonzero(adjacency))).long()
    return Data(num_nodes=len(ids), edge_index=directed_edges, locus_id=torch.as_tensor(ids))
