"""Train one model or score matched graphs with its saved parameters."""
from pathlib import Path
import numpy as np
import torch
from .incident import NeighborPairwise, collate_neighbors
from .training import fit_model, select_cutoff
from .pipeline import cohort, packed, bagset

@torch.inference_mode()
def graph_logits(model, group, dataset):
    graphs = packed(group, dataset)
    ids = sorted(graphs)
    scores = np.full(len(dataset[0]), np.nan)
    for start in range(0, len(ids), 128):
        batch = ids[start:start + 128]
        scores[batch] = model.trace_scores(collate_neighbors([graphs[i] for i in batch])).numpy()
    return scores


def train_one(dataset, checkpoint):
    labels, _, _, parts = dataset
    def prepare(name):
        matched = cohort(parts[name], dataset)
        return (*matched[:2], packed(matched, dataset))
    model = fit_model(11, prepare("fit"), prepare("early_stop"), labels)
    checkpoint = Path(checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint)
    return model


def load_one(checkpoint):
    model = NeighborPairwise(incident_only=True).eval()
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    return model


def calibration_cutoff(model, dataset):
    labels, _, _, parts = dataset
    matched = cohort(parts["calibration"], dataset)
    bags = bagset(matched, 10, 224)
    logits = graph_logits(model, matched, dataset)[bags].mean(axis=1)
    return select_cutoff(labels[bags[:, 0]], logits)
