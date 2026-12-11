"""Graph neural network for trace classification (CS224W proposal, Sec. 2): GAT by default, or GraphSAGE.

    h_v  = Linear( [x_v || p_v] ) + Emb(segment_v)                  node encoder (default)
    h_v  = Linear( p_v )                                            xyz only (segment_info=False)
    h_v  = MLP( [x_v || g_v] ) + Emb(segment_v)                     invariant geometric features g_v (n_geo > 0)
    h_v  <- act( NORM( MSG_self(h_v) + AGG_u MSG(h_u) ) )           n layers, AGG below; NORM = BatchNorm or none
                                                                    (residual=True adds h_v back after each layer)
    h_G   = ELU( sum_v softmax_v(Linear(h_v)) * MSG(h_v) )           virtual-node readout
    y_hat = sigmoid( w . h_G + b  [+ mean_v <w_{segment_v}, h_v>] )  optional segment-specific linear readout

AGG  gat   sum_u alpha_vu W h_u, single-head GATConv, alpha_vu = softmax_u( LeakyReLU(a . [W h_v || W h_u]) ).
           With attn_leaky=False the LeakyReLU slope is set to 1, which makes it the identity.
     sage  mean_u W h_u, GraphSAGE mean aggregator (SAGEConv without its root weight: the self-skip is the root term).
x_v = genomic position in the locus, p_v = centred xyz (randomly rotated in training, see train.py), g_v = features.py.
The segment inputs are safe only because graphs are visibility-matched (graphs.py).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, SAGEConv
from torch_geometric.utils import scatter, softmax

ACTIVATIONS = {"elu": F.elu, "none": lambda x: x}  # act after each layer; "none" keeps the layer linear
CONVS = ("gat", "sage")
NORMS = ("none", "batch")


def make_conv(kind, hidden, attn_leaky=True):
    if kind == "gat":
        return GATConv(hidden, hidden, add_self_loops=False, negative_slope=0.2 if attn_leaky else 1.0)
    return SAGEConv(hidden, hidden, aggr="mean", root_weight=False)


class ChromatinGNN(nn.Module):
    def __init__(self, n_bins=73, hidden=64, num_layers=3, dropout=0.2, act="elu", attn_leaky=True, segment_info=True,
                 conv="gat", norm="none", residual=False, n_geo=0, seg_readout=False):
        super().__init__()
        self.dropout, self.act, self.segment_info, self.residual = dropout, ACTIVATIONS[act], segment_info, residual
        self.conv, self.n_geo = conv, n_geo
        if n_geo:
            self.encoder = nn.Sequential(nn.Linear(1 + n_geo, hidden), nn.ELU(), nn.Linear(hidden, hidden))
            self.bin_emb = nn.Embedding(n_bins, hidden)
        elif segment_info:
            self.encoder = nn.Linear(1 + 3, hidden)      # genomic position + centred xyz
            self.bin_emb = nn.Embedding(n_bins, hidden)  # which DNA segment
        else:
            self.encoder = nn.Linear(3, hidden)          # centred xyz only
        self.convs = nn.ModuleList(make_conv(conv, hidden, attn_leaky) for _ in range(num_layers))
        self.skips = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(num_layers))
        self.norms = nn.ModuleList((nn.BatchNorm1d(hidden) if norm == "batch" else nn.Identity()) for _ in range(num_layers))
        self.gate = nn.Linear(hidden, 1)
        self.msg = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, 1)
        self.seg_w = None
        if seg_readout:
            self.seg_w = nn.Embedding(n_bins, hidden)
            nn.init.zeros_(self.seg_w.weight)

    def forward(self, data, return_attention=False):
        if self.n_geo:
            h = self.encoder(torch.cat([data.x, data.geo], -1)) + self.bin_emb(data.bin)
        elif self.segment_info:
            h = self.encoder(torch.cat([data.x, data.pos], -1)) + self.bin_emb(data.bin)
        else:
            h = self.encoder(data.pos)
        for conv, skip, norm in zip(self.convs, self.skips, self.norms):
            out = F.dropout(self.act(norm(skip(h) + conv(h, data.edge_index))), self.dropout, self.training)
            h = h + out if self.residual else out
        alpha = softmax(self.gate(h).squeeze(-1), data.batch)
        hg = F.elu(scatter(alpha[:, None] * self.msg(h), data.batch, 0, dim_size=data.num_graphs, reduce="sum"))
        logits = self.head(F.dropout(hg, self.dropout, self.training)).squeeze(-1)
        if self.seg_w is not None:
            s = (self.seg_w(data.bin) * h).sum(-1)
            logits = logits + scatter(s, data.batch, 0, dim_size=data.num_graphs, reduce="mean")
        return (logits, alpha) if return_attention else logits


def random_rotation(pos, batch, num_graphs):
    """Rotate each graph's coordinates by its own random 3D rotation."""
    q = torch.linalg.qr(torch.randn(num_graphs, 3, 3, device=pos.device)).Q
    q[:, :, 0] *= torch.linalg.det(q).sign()[:, None]  # det = +1
    return torch.einsum("nij,nj->ni", q[batch], pos)
