"""Shared code for experiments/pretrain (the augmented geometric GNN, final config augdrop3_tta8): data, pair-consistent
re-cuts and the model.

Geo-feature standardiser: fitted on the matched TRAINING nodes only (exactly as features.add_geometry), then applied
to every graph, including the augmented re-cuts.
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import scatter, softmax

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from chromatin2disease.features import Standardiser, node_features  # noqa: E402
from chromatin2disease.graphs import load_dataset  # noqa: E402

HERE = Path(__file__).resolve().parent
MIN_LOCI, CONTACT_NM = 37, 238.0


def set_threads():
    torch.set_num_threads(1)


# ----------------------------------------------------------------------------------------------- data
def load(seed, rep=None):
    """Matched split with standardised geo features (standardiser fitted on matched train nodes) -> data, info, st."""
    data, info = load_dataset(seed, MIN_LOCI, CONTACT_NM, rep, cache=str(ROOT / "cache"))
    for graphs, _ in data.values():
        for g in graphs:
            f, _ = node_features(g.pos.numpy(), g.bin.numpy(), info["scale"], CONTACT_NM)
            g.geo = torch.tensor(f, dtype=torch.float)
    st = Standardiser().fit(data["train"][0])
    for graphs, _ in data.values():
        st.transform(graphs)
    return data, info, st


def cut_graph(P, b, label, scale, st):
    """A supervised training graph from coordinates P (nm) at segments b (as graphs.to_graph + geo features)."""
    Pc = P - P.mean(0)
    D = np.linalg.norm(P[:, None] - P[None], axis=-1)
    i, j = np.nonzero((D < CONTACT_NM) & (np.abs(b[:, None] - b[None]) > 1))
    f, _ = node_features(Pc / scale, b, scale, CONTACT_NM)
    g = Data(x=torch.tensor(b[:, None] / 72.0, dtype=torch.float), pos=torch.tensor(Pc / scale, dtype=torch.float),
             bin=torch.tensor(b), edge_index=torch.tensor(np.stack([i, j])), y=torch.tensor([float(label)]),
             geo=torch.tensor(f, dtype=torch.float))
    st.transform([g])
    return g


# ----------------------------------------------------------------------------------------------- model
class RBF(nn.Module):
    def __init__(self, n, lo, hi):
        super().__init__()
        self.register_buffer("mu", torch.linspace(lo, hi, n))
        self.gamma = 1.0 / (2 * ((hi - lo) / (n - 1)) ** 2)

    def forward(self, d):
        return torch.exp(-self.gamma * (d[..., None] - self.mu) ** 2)


class CFConv(nn.Module):
    """Continuous-filter convolution with a filter of the 3D distance (nm) and the log genomic separation."""

    def __init__(self, hidden, n_rbf=16):
        super().__init__()
        self.rbf, self.sep_rbf = RBF(n_rbf, 0.0, 600.0), RBF(n_rbf, 0.0, math.log(73.0))
        self.filt = nn.Sequential(nn.Linear(2 * n_rbf, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.lin = nn.Linear(hidden, hidden)

    def forward(self, h, edge_index, dist, sep):
        src, dst = edge_index
        W = self.filt(torch.cat([self.rbf(dist), self.sep_rbf(sep)], -1))
        return scatter(self.lin(h)[src] * W, dst, 0, dim_size=h.shape[0], reduce="mean")


def chain_edges(batch, steps=2):
    """Both directions between nodes 1..steps apart in node order within a graph (nodes are sorted by segment)."""
    out = []
    for s in range(1, steps + 1):
        i = torch.arange(max(len(batch) - s, 0))
        i = i[batch[i] == batch[i + s]]
        out += [torch.stack([i, i + s]), torch.stack([i + s, i])]
    return torch.cat(out, 1)


class Net(nn.Module):
    """Geometric GNN: 75 invariant node features, 2 continuous-filter (SchNet-style) layers + BatchNorm + ELU, gate
    readout + segment readout. mask_tok, sep_rbf, dec and proj are unused; they stay so that a seed draws the same
    random numbers as the recorded runs and their saved best.pt weights still load."""

    def __init__(self, n_geo, hidden=64, layers=2, dropout=0.2, scale=1.0, n_bins=73):
        super().__init__()
        self.dropout, self.scale = dropout, scale
        self.encoder = nn.Sequential(nn.Linear(1 + n_geo, hidden), nn.ELU(), nn.Linear(hidden, hidden))
        self.bin_emb = nn.Embedding(n_bins, hidden)
        self.mask_tok = nn.Parameter(torch.zeros(hidden))
        self.convs = nn.ModuleList(CFConv(hidden) for _ in range(layers))
        self.skips = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
        self.norms = nn.ModuleList(nn.BatchNorm1d(hidden) for _ in range(layers))
        self.gate, self.msg, self.head = nn.Linear(hidden, 1), nn.Linear(hidden, hidden), nn.Linear(hidden, 1)
        self.seg_w = nn.Embedding(n_bins, hidden)
        nn.init.zeros_(self.seg_w.weight)
        # unused heads (see the class docstring)
        self.sep_rbf = RBF(16, 0.0, math.log(73.0))
        self.dec = nn.Sequential(nn.Linear(2 * hidden + 16, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.proj = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))

    def nodes(self, data):
        h = self.encoder(torch.cat([data.x, data.geo], -1)) + self.bin_emb(data.bin)
        ei = torch.cat([data.edge_index, chain_edges(data.batch)], 1)
        dist = (data.pos[ei[0]] - data.pos[ei[1]]).norm(dim=-1) * self.scale
        sep = torch.log((data.bin[ei[0]] - data.bin[ei[1]]).abs().float().clamp(min=1))
        for conv, skip, norm in zip(self.convs, self.skips, self.norms):
            h = F.dropout(F.elu(norm(skip(h) + conv(h, ei, dist, sep))), self.dropout, self.training)
        return h

    def pool(self, h, data):
        alpha = softmax(self.gate(h).squeeze(-1), data.batch)
        return F.elu(scatter(alpha[:, None] * self.msg(h), data.batch, 0, dim_size=data.num_graphs, reduce="sum"))

    def classify(self, h, data):
        hg = self.pool(h, data)
        logits = self.head(F.dropout(hg, self.dropout, self.training)).squeeze(-1)
        s = (self.seg_w(data.bin) * h).sum(-1)
        return logits + scatter(s, data.batch, 0, dim_size=data.num_graphs, reduce="mean")

    def forward(self, data):
        return self.classify(self.nodes(data), data)
