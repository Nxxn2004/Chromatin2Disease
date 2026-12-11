"""Optimize bag-level binary cross-entropy and calibrate on reserved training traces."""
import copy
import random

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .dataset import make_bags
from .incident import NeighborPairwise
from .incident import collate_neighbors as collate


def fit_model(seed, fit, stop, labels):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = NeighborPairwise(incident_only=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=.003, weight_decay=.0001)
    pairs, runs, graphs = fit
    stop_pairs, stop_runs, stop_graphs = stop
    stop_bags = make_bags(stop_pairs, stop_runs, 10, 225).reshape(-1, 10)
    batches = [collate([stop_graphs[i] for i in stop_bags[j:j+16].ravel()])
               for j in range(0, len(stop_bags), 16)]
    best_auc, best_epoch = -1., 0
    for epoch in range(1, 81):
        model.train()
        bags = make_bags(pairs, runs, 10, seed * 10000 + epoch)
        rng = np.random.default_rng(seed * 100000 + epoch)
        bags = bags[rng.permutation(len(bags))]
        for start in range(0, len(bags), 8):
            minibatch = bags[start:start+8].reshape(-1, 10)
            packed = collate([graphs[i] for i in minibatch.ravel()])
            logits = model.trace_scores(packed).reshape(-1, 10).mean(1)
            targets = torch.tensor(labels[minibatch[:, 0]], dtype=torch.float32)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            z = torch.cat([model.trace_scores(batch).reshape(-1, 10).mean(1) for batch in batches])
        auc = roc_auc_score(labels[stop_bags[:, 0]], z.numpy())
        if auc > best_auc + .0001:
            best_auc, best_epoch = auc, epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= 12:
            break
    model.load_state_dict(best_state)
    print(f"Seed {seed}, selected epoch {best_epoch}", flush=True)
    return model.eval()


def select_cutoff(truth, logits):
    values = np.unique(logits)
    candidates = np.r_[np.nextafter(values[0], -np.inf), (values[:-1] + values[1:]) / 2,
                       np.nextafter(values[-1], np.inf), 0.]
    decisions = logits[:, None] >= candidates
    positive = truth == 1
    # This integer objective ranks cutoffs by balanced accuracy without rounding ties.
    quality = (decisions[positive].sum(0) * (~positive).sum()
               + (~decisions[~positive]).sum(0) * positive.sum())
    tied = candidates[quality == quality.max()]
    return float(tied[np.argmin(np.abs(tied))])
