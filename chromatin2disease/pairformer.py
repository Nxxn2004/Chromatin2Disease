"""Pair-biased graph transformer on the complete graph of each trace (train.py --arch pair).

Each trace is placed on the 73-segment grid (node i = segment i, masked where the matched pair lacks it), so every
segment pair is an edge and the work is batched matmuls on a 73 x 73 pair tensor.

    node    h_i = Linear([x_i || p_i]) + Emb(i)                   p_i = centred xyz / scale (rotated in training)
    pairs   c_ij = sum_k rbf_k(d_ij) W(i, j, k)                    d_ij = 3D distance in nm
            W(i, j, k) = A[k] + S[|i - j|, k] + sum_r U_ir U_jr C[r, k]
            a low-rank distance-response curve per segment pair, for every channel
    layer   pre-LN multi-head attention, softmax_j(q_i . k_j / sqrt(d_h) + c^(layer, head)_ij), FFN, residuals
    readout softmax-gate node pooling || LayerNorm(mean over the trace's pairs of the readout channels c^read_ij)
With layers=0 it is only the node pooling plus the pair readout, an additive model of soft contacts.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Layer(nn.Module):
    def __init__(self, d, heads, dropout, attn_dropout):
        super().__init__()
        self.H, self.dh, self.dropout, self.attn_dropout = heads, d // heads, dropout, attn_dropout
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, h, bias, key_mask):
        B, n, d = h.shape
        q, k, v = self.qkv(self.ln1(h)).view(B, n, 3, self.H, self.dh).permute(2, 0, 3, 1, 4)
        s = (q @ k.transpose(-1, -2) / self.dh ** 0.5 + bias).masked_fill(~key_mask[:, None], float("-inf"))
        a = F.dropout(torch.softmax(s, -1), self.attn_dropout, self.training)
        h = h + F.dropout(self.o((a @ v).transpose(1, 2).reshape(B, n, d)), self.dropout, self.training)
        return h + F.dropout(self.ffn(self.ln2(h)), self.dropout, self.training)


class PairTransformer(nn.Module):
    def __init__(self, n_bins=73, hidden=64, num_layers=2, dropout=0.2, scale=1.0, heads=4, rank=6, n_rbf=10,
                 rbf_max=1100.0, read_dim=8, attn_dropout=0.1):
        super().__init__()
        self.n, self.scale, self.heads, self.dropout = n_bins, scale, heads, dropout
        self.node_in = nn.Linear(4, hidden)
        self.bin_emb = nn.Embedding(n_bins, hidden)
        self.register_buffer("centers", torch.linspace(0, rbf_max, n_rbf))
        self.width = rbf_max / (n_rbf - 1)
        i = torch.arange(n_bins)
        self.register_buffer("sep", (i[:, None] - i[None]).abs())
        self.n_bias, self.n_read = heads * num_layers, read_dim
        channels = self.n_bias + read_dim
        self.A = nn.Parameter(torch.randn(n_rbf, channels) * 0.1)
        self.S = nn.Parameter(torch.zeros(n_bins, n_rbf, channels))
        self.U = nn.Parameter(torch.randn(n_bins, rank) * 0.3)
        self.Cr = nn.Parameter(torch.zeros(rank, n_rbf, channels))
        self.layers = nn.ModuleList(Layer(hidden, heads, dropout, attn_dropout) for _ in range(num_layers))
        self.ln = nn.LayerNorm(hidden)
        self.gate, self.msg = nn.Linear(hidden, 1), nn.Linear(hidden, hidden)
        self.read_ln = nn.LayerNorm(read_dim)
        self.head = nn.Linear(hidden + read_dim, 1)

    def pair_weights(self):
        n, K, C = self.n, *self.A.shape
        uu = (self.U[:, None] * self.U[None]).reshape(n * n, -1)
        return self.A + self.S[self.sep] + (uu @ self.Cr.reshape(len(self.Cr), -1)).view(n, n, K, C)  # (n, n, K, C)

    def forward(self, data):
        B, n = data.num_graphs, self.n
        P = data.pos.new_zeros(B, n, 3)
        M = torch.zeros(B, n, dtype=torch.bool, device=data.pos.device)
        P[data.batch, data.bin], M[data.batch, data.bin] = data.pos, True
        x = torch.arange(n, dtype=P.dtype, device=P.device)[None, :, None].expand(B, n, 1) / (n - 1)
        h = self.node_in(torch.cat([x, P], -1)) + self.bin_emb.weight[None]
        with torch.no_grad():
            D = torch.cdist(P * self.scale, P * self.scale)
            rbf = torch.exp(-((D[..., None] - self.centers) / self.width) ** 2)       # (B, n, n, K)
        W = self.pair_weights()
        c = torch.bmm(rbf.permute(1, 2, 0, 3).reshape(n * n, B, -1), W.reshape(n * n, *W.shape[2:]))
        c = c.view(n, n, B, -1).permute(2, 0, 1, 3)                                   # (B, n, n, C)
        pm = M[:, :, None] & M[:, None, :]
        eye = torch.eye(n, dtype=torch.bool, device=M.device)[None]
        for l, layer in enumerate(self.layers):  # padded segments attend only to themselves, never seen by real ones
            h = layer(h, c[..., l * self.heads:(l + 1) * self.heads].permute(0, 3, 1, 2), pm | eye)
        h = self.ln(h)
        g = self.gate(h).squeeze(-1).masked_fill(~M, float("-inf"))
        hg = F.elu((torch.softmax(g, -1)[..., None] * self.msg(h).masked_fill(~M[..., None], 0.0)).sum(1))
        valid = (pm & ~eye).float()
        r = (c[..., self.n_bias:] * valid[..., None]).sum((1, 2)) / valid.sum((1, 2)).clamp(min=1)[:, None]
        hg = torch.cat([hg, self.read_ln(r)], -1)
        return self.head(F.dropout(hg, self.dropout, self.training)).squeeze(-1)
