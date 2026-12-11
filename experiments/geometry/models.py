"""Local-frame geometric message passing (rotation invariant by construction; no augmentation needed).

Node input   s_v = MLP([x_v || geo_v]) + Emb(bin_v)                 (geo: 75 repo invariant features)
Edges        E_R = {(u, v): d_uv < R nm, |b_u - b_v| > 1}  U  chain edges (1, 2 steps in present-node order)
Edge basis   e_uv = [RBF16(d_uv; 0..R+100 nm) || RBF16(log|b_u - b_v|) || a_uv]
             a_uv = local-chain-frame angles: chain frame at v: t_v = unit(p_next - p_prev),
             n_v = unit(p_next + p_prev - 2 p_v, orthogonalised to t_v), b_v = t_v x n_v; with r = unit(p_u - p_v):
             a_uv = [r.t_v, r.n_v, chi(r.b_v), -r.t_u, -r.n_u, chi(-r.b_u), t_u.t_v, n_u.n_v, chi(t_u.b_v)],
             chi = identity (chiral) or |.| (mirror invariant).  DimeNet-lite: bond/torsion-type angles per edge.
Layer        s_v <- drop(ELU(BN(W_s s_v + mean_u (W s_u) * F(e_uv))))         continuous filter F = 2-layer MLP
Readout      softmax-gate pooled vector (as chromatin2disease.model) + zero-initialised segment-specific readout
             mean_v <w_{bin_v}, s_v>.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import scatter, softmax


class RBF(nn.Module):
    def __init__(self, n, lo, hi):
        super().__init__()
        self.register_buffer("mu", torch.linspace(lo, hi, n))
        self.gamma = 1.0 / (2 * ((hi - lo) / (n - 1)) ** 2)

    def forward(self, d):
        return torch.exp(-self.gamma * (d[..., None] - self.mu) ** 2)


def mlp(i, h, o, act=nn.SiLU):
    return nn.Sequential(nn.Linear(i, h), act(), nn.Linear(h, o))


def neighbours(batch):
    """prev / next node index within the same graph (self if at an end)."""
    n = batch.shape[0]
    idx = torch.arange(n)
    prev, nxt = idx.clone(), idx.clone()
    same = batch[1:] == batch[:-1]
    prev[1:][same] = idx[:-1][same]
    nxt[:-1][same] = idx[1:][same]
    return prev, nxt


def unit(v, eps=1e-6):
    return v / (v.norm(dim=-1, keepdim=True) + eps)


def chain_frames(pos, batch):
    prev, nxt = neighbours(batch)
    t = unit(pos[nxt] - pos[prev])
    k = pos[nxt] + pos[prev] - 2 * pos
    n = unit(k - (k * t).sum(-1, keepdim=True) * t)
    return t, n, torch.cross(t, n, dim=-1), k


class CFConv(nn.Module):
    def __init__(self, hidden, n_edge):
        super().__init__()
        self.filt = mlp(n_edge, hidden, hidden)
        self.lin = nn.Linear(hidden, hidden)
        self.skip = nn.Linear(hidden, hidden)

    def forward(self, s, ei, e):
        m = scatter(self.lin(s)[ei[0]] * self.filt(e), ei[1], 0, dim_size=s.shape[0], reduce="mean")
        return self.skip(s) + m



class GeoMP(nn.Module):
    def __init__(self, n_geo, hidden=64, layers=2, radius=238, dropout=0.2, chiral=False, scale=1.0, n_bins=73,
                 use_geo=True):
        super().__init__()
        self.layers, self.radius, self.dropout, self.chiral = layers, radius, dropout, chiral
        self.scale, self.use_geo = scale, use_geo
        n_in = 1 + (n_geo if use_geo else 0)
        self.enc = nn.Sequential(nn.Linear(n_in, hidden), nn.ELU(), nn.Linear(hidden, hidden))
        self.bin_emb = nn.Embedding(n_bins, hidden)
        self.rbf = RBF(16, 0.0, radius + 100.0)
        self.sep_rbf = RBF(16, 0.0, math.log(73.0))
        self.convs = nn.ModuleList(CFConv(hidden, 32 + 9) for _ in range(layers))
        self.norms = nn.ModuleList(nn.BatchNorm1d(hidden) for _ in range(layers))
        self.gate, self.msg, self.head = nn.Linear(hidden, 1), nn.Linear(hidden, hidden), nn.Linear(hidden, 1)
        self.seg_w = nn.Embedding(n_bins, hidden)
        nn.init.zeros_(self.seg_w.weight)

    def edge_basis(self, x, ei, bins):
        d = (x[ei[0]] - x[ei[1]]).norm(dim=-1) * self.scale
        sep = torch.log((bins[ei[0]] - bins[ei[1]]).abs().float().clamp(min=1))
        return torch.cat([self.rbf(d), self.sep_rbf(sep)], -1)

    def forward(self, data):
        inp = [data.x] + ([data.geo] if self.use_geo else [])
        s = self.enc(torch.cat(inp, -1)) + self.bin_emb(data.bin)
        ei = getattr(data, f"e{self.radius}_index")
        pos, batch = data.pos, data.batch
        t, n, b, _ = chain_frames(pos, batch)
        r = unit(pos[ei[0]] - pos[ei[1]])
        src, dst = ei
        chi = (lambda z: z) if self.chiral else torch.abs
        dot = lambda a, c: (a * c).sum(-1, keepdim=True)
        a = torch.cat([dot(r, t[dst]), dot(r, n[dst]), chi(dot(r, b[dst])), -dot(r, t[src]), -dot(r, n[src]),
                       chi(-dot(r, b[src])), dot(t[src], t[dst]), dot(n[src], n[dst]), chi(dot(t[src], b[dst]))], -1)
        e = torch.cat([self.edge_basis(pos, ei, data.bin), a], -1)
        nb = int(batch.max()) + 1
        for conv, norm in zip(self.convs, self.norms):
            s = F.dropout(F.elu(norm(conv(s, ei, e))), self.dropout, self.training)
        alpha = softmax(self.gate(s).squeeze(-1), batch)
        hg = F.elu(scatter(alpha[:, None] * self.msg(s), batch, 0, dim_size=nb, reduce="sum"))
        logits = self.head(F.dropout(hg, self.dropout, self.training)).squeeze(-1)
        seg = (self.seg_w(data.bin) * s).sum(-1)
        return logits + scatter(seg, batch, 0, dim_size=nb, reduce="mean")
