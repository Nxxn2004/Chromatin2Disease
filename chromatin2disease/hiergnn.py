"""Two-level (segment -> fixed window) GNN with block-edge readouts (train.py --arch hier).

Port of config ``pnb4_8`` of experiments/hierarchy/run.py (see experiments/hierarchy/NOTES.md), keeping only the code
paths that config uses. Each trace is placed on the 73-segment grid (m_i = 1 iff segment i is present), with
g_i = the standardised invariant node features of features.py and D_ij = pairwise 3D distance in nm.
s(d; c) = sigmoid((c - d) / (c / 4)) is a soft contact at c nm.

Segments (no message passing at this level):

    h_i = m_i (MLP(Drop_0.1(g_i)) + E_seg[i])

Branch w in {4, 8}: K_w contiguous windows of w segments (S_ic = 1 iff segment i is in window c, K_4 = 19, K_8 = 10):

    n_c = sum_i S_ic m_i,   q_c = [n_c > 0.5],   pi_c = n_c / sum_d n_d
    B^r_c = mean over present pairs i != j inside window c of s(D_ij; r),  r in {150, 238, 400}, z-scored (TRAIN stats)
    u_c^0 = q_c (sum_i S_ic m_i h_i / n_c + E_dom[c] + L(B_c))
  block edges, one per window pair (c, d), from the full w x w block of z-scored 238 nm soft contacts
    Z_ij = m_i m_j (s(D_ij; 238) - mu_ij) / sd_ij                                (mu_ij, sd_ij from TRAIN traces)
    E_cd = p_cd ELU(sym(MLP([Drop_0.1(Z_block cd) ; (m m^T)_block cd]) + P_cd)),   p_cd = [block has a present pair]
  one edge-conditioned window layer (mean over present d, including d = c)
    u_c = q_c Drop_0.3(ELU(LN(W_0 u_c^0 + mean_d E_cd * V u_d^0)))
  features f_w = [sum_c pi_c u_c ; mean_cd E_cd],  linear terms l_w = sum_c pi_c <a_c, u_c> + mean_cd <W_cd, E_cd>

Readout (n = present segments; the linear readout weights s, a, W start at zero):

    logit = w . Drop_0.3(ELU([mean_i h_i ; f_4 ; f_8])) + b + (1/n) sum_i <s_i, h_i> + l_4 + l_8

The windows are fixed by segment index and use no data. The only fitted statistics (window-contact and pair z-scores)
come from training traces, via ``contact_stats`` (train.py prepare()), like the features.py standardiser.
For exact reproduction of the experiment, distances are computed in float64 and the z-scored blocks are rounded to
float16 (the experiment cached them that way).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

CUTS = (150.0, 238.0, 400.0)  # soft-contact radii of the window-contact features (nm)
BLOCK_NM = 238.0              # soft-contact radius of the block-edge inputs (nm)


def soft(D, c):
    return torch.sigmoid((c - D) / (c / 4.0))


def window_assign(n, w):
    """(n, K) membership of contiguous windows [c w, c w + w); the last one is cut at n."""
    K = max(1, math.ceil((n - w) / w)) + 1 if w < n else 1
    S = torch.zeros(n, K)
    for c in range(K):
        S[c * w:min(n, c * w + w), c] = 1
    return S


def dense(data, n, scale, geo=True):
    """PyG batch -> (geo (B, n, F) or None, mask (B, n), D (B, n, n) in nm); zeros in empty slots."""
    B = data.num_graphs
    m = torch.zeros(B, n, dtype=torch.bool, device=data.pos.device)
    m[data.batch, data.bin] = True
    P = data.pos.new_zeros(B, n, 3, dtype=torch.float64)
    P[data.batch, data.bin] = data.pos.double() * scale
    D = ((P[:, :, None] - P[:, None]).norm(dim=-1) * (m[:, :, None] & m[:, None])).float()
    X = None
    if geo:
        X = data.geo.new_zeros(B, n, data.geo.shape[1])
        X[data.batch, data.bin] = data.geo
    return X, m, D


def window_contacts(D, m, S):
    """(B, K, K, R) mean soft contact over present pairs i != j between / within windows, window sizes n_c (B, K), and
    pair counts (B, K, K). Only the within-window (diagonal) entries are used downstream."""
    St = S[None] * m[..., None].float()
    pm = (m[:, :, None] & m[:, None, :]).float() * (1 - torch.eye(D.shape[1], device=D.device))[None]
    den = torch.einsum("bic,bij,bjd->bcd", St, pm, St)
    B = torch.stack([torch.einsum("bic,bij,bjd->bcd", St, soft(D, c) * pm, St) / den.clamp(min=1e-3) for c in CUTS], -1)
    return B, St.sum(1), den


@torch.no_grad()
def contact_stats(graphs, n, scale, windows=(4, 8)):
    """Training-trace z-score statistics: per window (mean, sd) of the window contacts, and per segment pair (mean, sd)
    of the 238 nm soft contact over traces where both segments are present."""
    from torch_geometric.data import Batch
    _, m, D = dense(Batch.from_data_list(graphs), n, scale, geo=False)
    out = {}
    for w in windows:
        S, s1, s2, cnt = window_assign(n, w), 0, 0, 0
        for i in range(0, len(m), 512):
            Bw, _, den = window_contacts(D[i:i + 512], m[i:i + 512], S)
            k = (den > 1e-3).float()[..., None]
            s1, s2, cnt = s1 + (Bw * k).sum(0), s2 + (Bw ** 2 * k).sum(0), cnt + k.sum(0)
        mu = s1 / cnt.clamp(min=1)
        out[w] = (mu, (s2 / cnt.clamp(min=1) - mu ** 2).clamp(min=1e-6).sqrt() + 1e-3)  # (K, K, R) each
    P = (m[:, :, None] & m[:, None]).float()
    cnt, X = P.sum(0).clamp(min=1), soft(D, BLOCK_NM)
    mu = (X * P).sum(0) / cnt
    out["pair"] = (mu, (((X - mu) ** 2) * P).sum(0).div(cnt).sqrt() + 1e-2)
    return out


class WindowLayer(nn.Module):
    """u_c <- ELU(LN(W_0 u_c + mean_{d present} E_cd * V u_d))."""

    def __init__(self, h):
        super().__init__()
        self.self_lin, self.ln, self.v = nn.Linear(h, h), nn.LayerNorm(h), nn.Linear(h, h, bias=False)

    def forward(self, u, q, E):
        w = (q[:, None, :] & q[:, :, None]).float()[..., None]
        return F.elu(self.ln(self.self_lin(u) + (E * self.v(u)[:, None] * w).sum(2) / w.sum(2).clamp(min=1)))


class WindowBranch(nn.Module):
    """Segments -> K fixed windows of w segments -> one edge-conditioned layer; pooled features and linear terms."""

    def __init__(self, n, w, hidden, layers, dropout, in_drop, win_stats, pair_stats):
        super().__init__()
        self.w, self.dropout, self.in_drop = w, dropout, in_drop
        self.register_buffer("S", window_assign(n, w))
        self.K = K = self.S.shape[1]
        self.register_buffer("b_mu", win_stats[0])
        self.register_buffer("b_sd", win_stats[1])
        self.register_buffer("pz_mu", pair_stats[0])
        self.register_buffer("pz_sd", pair_stats[1])
        self.dom_emb = nn.Embedding(K, hidden)
        nn.init.normal_(self.dom_emb.weight, std=0.1)
        self.diag_lin = nn.Linear(len(CUTS), hidden)
        self.layers = nn.ModuleList(WindowLayer(hidden) for _ in range(layers))
        self.dom_w = nn.Parameter(torch.zeros(K, hidden))
        self.blk_enc = nn.Sequential(nn.Linear(2 * w * w, hidden), nn.ELU(), nn.Linear(hidden, hidden))
        self.pair_emb = nn.Parameter(0.1 * torch.randn(K, K, hidden))
        self.blk_w = nn.Parameter(torch.zeros(K, K, hidden))

    def blocks(self, D, m):
        """(B, K, K, w*w) z-scored soft contacts and pair-presence of every window-pair block (zero-padded at the end)."""
        w, K, n = self.w, self.K, D.shape[1]
        pm = (m[:, :, None] & m[:, None, :]).float()
        Z = (soft(D, BLOCK_NM) - self.pz_mu) / self.pz_sd * pm
        pad = K * w - n
        Z, pm = F.pad(Z, (0, pad, 0, pad)), F.pad(pm, (0, pad, 0, pad))
        cut = lambda A: A.unfold(1, w, w).unfold(2, w, w).reshape(-1, K, K, w * w)
        return cut(Z).half().float(), cut(pm)

    def forward(self, h, D, m):
        Bw, nc, den = window_contacts(D, m, self.S)
        q = nc > 0.5
        Bz = (Bw - self.b_mu) / self.b_sd * (den[..., None] > 1e-3)
        Bz = torch.diagonal(Bz, dim1=1, dim2=2).transpose(1, 2)  # (B, K, R) within-window contacts
        u = torch.einsum("bic,bih->bch", self.S[None] * m[..., None].float(), h) / nc.clamp(min=1e-3)[..., None]
        u = (u + self.dom_emb.weight[None] + self.diag_lin(Bz)) * q[..., None]
        Zb, Mb = self.blocks(D, m)
        E = self.blk_enc(torch.cat([F.dropout(Zb, self.in_drop, self.training), Mb], -1)) + self.pair_emb[None]
        pw = (Mb.sum(-1) > 0).float()
        E = F.elu((E + E.transpose(1, 2)) / 2) * pw[..., None]
        for layer in self.layers:
            u = F.dropout(layer(u, q, E), self.dropout, self.training) * q[..., None]
        npairs = pw.sum((1, 2))
        e_feat = (E * pw[..., None]).sum((1, 2)) / npairs[:, None]
        logit = 0.0 + (E * self.blk_w[None] * pw[..., None]).sum((1, 2, 3)) / npairs
        pi = nc / nc.sum(1, keepdim=True)
        u_feat = (pi[..., None] * u).sum(1)
        logit = logit + (pi * (u * self.dom_w[None]).sum(-1)).sum(1)
        # (op order as in the experiment: it fixes the order autograd accumulates gradients, so a seed reproduces it)
        return [u_feat, e_feat], logit


class HierGNN(nn.Module):
    """PyG batch (pos, bin, geo, batch) -> one logit per trace."""

    def __init__(self, n_bins, n_geo, scale, stats, hidden=32, dropout=0.3, layers=1, windows=(4, 8), in_drop=0.1):
        super().__init__()
        self.n, self.scale, self.dropout, self.in_drop = n_bins, float(scale), dropout, in_drop
        self.enc = nn.Sequential(nn.Linear(n_geo, hidden), nn.ELU(), nn.Linear(hidden, hidden))
        self.seg_emb = nn.Embedding(n_bins, hidden)
        nn.init.normal_(self.seg_emb.weight, std=0.1)
        self.branches = nn.ModuleList(WindowBranch(n_bins, w, hidden, layers, dropout, in_drop, stats[w], stats["pair"])
                                      for w in windows)
        self.seg_w = nn.Parameter(torch.zeros(n_bins, hidden))
        self.head = nn.Linear(hidden * (1 + 2 * len(windows)), 1)

    def forward(self, data):
        x, m, D = dense(data, self.n, self.scale)
        mf = m.float()
        h = (self.enc(F.dropout(x, self.in_drop, self.training)) + self.seg_emb.weight[None]) * mf[..., None]
        n = mf.sum(1, keepdim=True)
        feats, logit = [], 0.0
        for br in self.branches:
            f, lo = br(h, D, m)
            feats += f
            logit = logit + lo
        feats.insert(0, h.sum(1) / n)
        logit = logit + (h * self.seg_w[None]).sum(-1).sum(1) / n.squeeze(1)
        g = F.dropout(F.elu(torch.cat(feats, -1)), self.dropout, self.training)
        return logit + self.head(g).squeeze(-1)
