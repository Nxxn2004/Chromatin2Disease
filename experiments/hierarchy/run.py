"""Multi-scale / hierarchical GNNs on the 73-slot dense layout of the matched CTCF chr6 traces.

Level 1 (segments, n <= 73 present):
    h_i^0 = MLP(g_i) + E_seg[i]                                   g_i = 75 invariant features (features.py)
    A^r_ij = m_i m_j [|i-j|>1] sigmoid((c_r - d_ij)/w_r)           soft contacts at c_r in {150, 238, 400} nm (R-GCN)
    A^ch_ij = m_i m_j [1 <= |i-j| <= 2]                            chain relation
    h^{l+1} = Drop(ELU(BN(h^l W_0 + sum_r D_r^-1 A^r h^l W_r)))    D_r = diag(1 + rowsum A^r)
Pooling to K domains with an assignment S (73 x K) SHARED across traces (indexed by segment id):
    fixed   S = one-hot windows of w segments, or domains between insulation minima of the TRAINING mean contact map
    learned S = softmax(P / tau) per segment, P a free 73 x K parameter (initialised from windows or randomly)
    S~ = diag(m) S;  n_c = sum_i S~_ic;  H_c = (S~^T h)_c / n_c
    B^r = S~^T Ã^r S~ / (n n^T)  (mean soft contact between / within domains, all pairs i != j)
Level 2 (domains, dense K-node graph):
    u_c^0 = H_c + E_dom[c] + Lin([B^r_cc]_r)
    u^{l+1} = Drop(ELU(LN(u^l V_0 + sum_r norm(B^r_offdiag) u^l V_r)))        (or attention biased by B)
Readout:
    logit = w . ELU([mean_i h_i || sum_c q_c u_c]) + mean_c q_c <a_c, u_c> [+ <Wb, z(B)>]   q_c = n_c / sum n
    the last term (option dpair) is a linear readout on the z-scored domain contact map.

    python experiments/hierarchy/run.py --config pnb4_8 --seed 0
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
from chromatin2disease.train import evaluate  # noqa: E402

N = 73
KEYS_ORDER = ["label", "label_name", "replicate", "file", "trace_id", "trace", "pair", "n_nodes", "logit"]

BASE = dict(hidden=32, seg_layers=1, dom_layers=1, pool="win", win=8, K=None, tau=1.0, pool_init="win",
            rel_cut=(150.0, 238.0, 400.0), chain=True, dom_rel_cut=(150.0, 238.0, 400.0), dom_mode="gcn",
            dpair=False, dpair_l2=1e-2, seg_readout=True, dom_readout=True, dropout=0.3, in_drop=0.1,
            lr=1e-3, wd=1e-2, batch=64, epochs=60, patience=10, ent=0.0, smooth=0.0, levels=1, unet=False,
            contact_rows=False, vnode=False, ins_w=5, inits=1, block=False, block_readout=True, branches=None, aux=0.0,
            stride=None, node_drop=0.0, ema=0.0, jitter=0.0, init_offset=0, blk_ch=("s238",), pos_emb=True, edge_upd=False,
            seg_id=True, use_geo=True)  # seg_id / use_geo: ablation switches (False drops E_seg / zeroes the geo inputs)

CONFIGS = {  # the frozen final config; its ablations override single keys with --hp (experiments/final/jobs.txt)
    "pnb4_8": dict(seg_layers=0, branches=[dict(pool="win", win=4, block=True, dom_mode="edge"),
                                           dict(pool="win", win=8, block=True, dom_mode="edge")]),
}


def load_config(name, overrides=None):
    cfg = dict(BASE)
    if name in CONFIGS:
        cfg.update(CONFIGS[name])
    if overrides:
        cfg.update(overrides)
    return cfg


# --------------------------------------------------------------------------------------------------- assignments
def n_windows(win, stride=None):
    stride = stride or win
    return max(1, math.ceil((N - win) / stride)) + 1 if win < N else 1


def window_assign(win, stride=None):
    """(73, K) membership of windows of `win` segments every `stride` (overlapping if stride < win)."""
    stride = stride or win
    K = n_windows(win, stride)
    S = torch.zeros(N, K)
    for c in range(K):
        S[c * stride:min(N, c * stride + win), c] = 1
    return S


def insulation_assign(train, w=5, min_size=4):
    """Domains between local minima of the insulation score of the TRAINING mean soft-contact map."""
    M = train["mask"].float()
    P = M[:, :, None] * M[:, None]
    mean = ((torch.sigmoid((238 - train["D"]) / 60) * P).sum(0) / P.sum(0).clamp(min=1)).numpy()
    ins = np.array([mean[max(0, i - w):i, i + 1:i + 1 + w].mean() if 0 < i < N - 1 else np.inf for i in range(N)])
    cand = [i for i in range(1, N - 1) if ins[i] <= ins[i - 1] and ins[i] <= ins[i + 1]]
    cand.sort(key=lambda i: ins[i])
    bounds = []
    for i in cand:  # greedy, keep domains >= min_size
        if all(abs(i - b) >= min_size for b in bounds) and i >= min_size and N - i >= min_size:
            bounds.append(i)
    bounds = sorted(bounds)
    edges = [0] + bounds + [N]
    S = torch.zeros(N, len(edges) - 1)
    for c, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        S[a:b, c] = 1
    return S, bounds


# --------------------------------------------------------------------------------------------------- model
def soft(Dm, c):
    return torch.sigmoid((c - Dm) / (c / 4.0))


class SegLayer(nn.Module):
    def __init__(self, h, R):
        super().__init__()
        self.self_lin = nn.Linear(h, h)
        self.rel = nn.ModuleList(nn.Linear(h, h, bias=False) for _ in range(R))
        self.bn = nn.BatchNorm1d(h)

    def forward(self, h, A, m):  # h (B,N,H), A (B,R,N,N), m (B,N)
        out = self.self_lin(h)
        for r, lin in enumerate(self.rel):
            Ar = A[:, r]
            out = out + torch.bmm(Ar / (1 + Ar.sum(-1, keepdim=True)), lin(h))
        flat = out[m]
        out = torch.zeros_like(out)
        out[m] = self.bn(flat)
        return F.elu(out)


class DomLayer(nn.Module):
    def __init__(self, h, R, mode="gcn", heads=4):
        super().__init__()
        self.mode = mode
        self.self_lin = nn.Linear(h, h)
        self.ln = nn.LayerNorm(h)
        if mode == "gcn":
            self.rel = nn.ModuleList(nn.Linear(h, h, bias=False) for _ in range(R))
        elif mode == "edge":
            self.v = nn.Linear(h, h, bias=False)
        elif mode == "edge_attn":  # transformer over domains, attention biased by the block-edge embeddings
            self.heads = heads
            self.qkv = nn.Linear(h, 3 * h)
            self.ebias = nn.Linear(h, heads)
            self.ev = nn.Linear(h, h, bias=False)
            self.o = nn.Linear(h, h)
        else:  # attention with domain-contact bias
            self.heads = heads
            self.qkv = nn.Linear(h, 3 * h)
            self.bias = nn.Linear(R, heads)
            self.o = nn.Linear(h, h)

    def forward(self, u, Bz, qmask, E=None):  # u (B,K,H), Bz (B,K,K,R) standardised domain contacts, qmask (B,K)
        out = self.self_lin(u)
        Bsz, K, H = u.shape
        if self.mode == "edge":  # edge-conditioned: mean_d E_cd * (V u_d), E from the full sub-block of contacts
            w = (qmask[:, None, :] & qmask[:, :, None]).float()[..., None]
            out = out + (E * self.v(u)[:, None] * w).sum(2) / w.sum(2).clamp(min=1)
        elif self.mode == "edge_attn":
            dh = H // self.heads
            q, k, v = self.qkv(u).view(Bsz, K, 3, self.heads, dh).unbind(2)
            att = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dh) + self.ebias(E).permute(0, 3, 1, 2)
            att = att.masked_fill(~qmask[:, None, None, :], -1e9).softmax(-1)
            msg = torch.einsum("bhij,bjhd->bihd", att, v).reshape(Bsz, K, H)
            msg = msg + torch.einsum("bhij,bijc->bic", att, self.ev(E)) / self.heads
            out = out + self.o(msg)
        elif self.mode == "gcn":
            W = torch.sigmoid(Bz) * qmask[:, None, :, None] * qmask[:, :, None, None]
            W = W * (1 - torch.eye(K, device=u.device))[None, :, :, None]
            for r, lin in enumerate(self.rel):
                Wr = W[..., r]
                out = out + torch.bmm(Wr / (1 + Wr.sum(-1, keepdim=True)), lin(u))
        else:
            q, k, v = self.qkv(u).view(Bsz, K, 3, self.heads, H // self.heads).unbind(2)
            att = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(H // self.heads)
            att = att + self.bias(Bz).permute(0, 3, 1, 2)
            att = att.masked_fill(~qmask[:, None, None, :], -1e9).softmax(-1)
            out = out + self.o(torch.einsum("bhij,bjhd->bihd", att, v).reshape(Bsz, K, H))
        return F.elu(self.ln(out))


def channels(Dm, specs):
    """(B,C,N,N) pair channels for the block encoder: 'sXXX' soft contact at XXX nm, 'logd' log distance."""
    return torch.stack([torch.log(Dm.clamp(min=1.0)) if c == "logd" else soft(Dm, float(c[1:])) for c in specs], 1)


BRANCH_KEYS = ("pool", "win", "K", "tau", "pool_init", "dom_layers", "dom_mode", "dpair", "block", "block_readout",
               "dom_readout", "ins_w")


def branch_cfgs(cfg):
    """One dict per domain branch: cfg["branches"] (list of overrides) or the top-level pooling settings."""
    if cfg.get("branches"):
        return [dict(cfg, **b) for b in cfg["branches"]]
    return [] if cfg["pool"] == "none" else [dict(cfg)]


class DomainBranch(nn.Module):
    """Segments -> K domains (shared assignment S) -> dense domain GNN; returns pooled features and logit terms."""

    def __init__(self, cfg, H, S_fixed, Bstats):
        super().__init__()
        self.cfg, self.pool = cfg, cfg["pool"]
        if self.pool == "learn":
            K = cfg["K"]
            if cfg["pool_init"] == "win":
                init = 3.0 * pad_cols(window_assign(math.ceil(N / K)), K) + 0.1 * torch.randn(N, K)
            else:
                init = 0.5 * torch.randn(N, K)
            self.P = nn.Parameter(init)
        else:
            self.register_buffer("S_fixed", S_fixed)
            K = S_fixed.shape[1]
        self.K = K
        Rd = len(cfg["dom_rel_cut"])
        self.register_buffer("b_mu", Bstats[0])
        self.register_buffer("b_sd", Bstats[1])
        self.dom_emb = nn.Embedding(K, H)
        nn.init.normal_(self.dom_emb.weight, std=0.1)
        self.diag_lin = nn.Linear(Rd, H)
        self.dom_layers = nn.ModuleList(DomLayer(H, Rd, cfg["dom_mode"]) for _ in range(cfg["dom_layers"]))
        self.n_feat = H
        if cfg["dom_readout"]:
            self.dom_w = nn.Parameter(torch.zeros(K, H))
        if cfg["dpair"]:
            self.dpair_w = nn.Parameter(torch.zeros(K, K, Rd))
        if cfg["block"]:
            w = cfg["win"]
            self.register_buffer("pz_mu", Bstats[2])
            self.register_buffer("pz_sd", Bstats[3])
            self.blk_enc = nn.Sequential(nn.Linear((len(cfg["blk_ch"]) + 1) * w * w, H), nn.ELU(), nn.Linear(H, H))
            self.pair_emb = nn.Parameter(0.1 * torch.randn(K, K, H)) if cfg["pos_emb"] else None
            if cfg["edge_upd"]:  # E_cd <- E_cd + MLP([E_cd, u_c + u_d, u_c * u_d]) after every domain layer
                self.e_upd = nn.ModuleList(nn.Sequential(nn.Linear(3 * H, H), nn.ELU(), nn.Linear(H, H))
                                           for _ in range(cfg["dom_layers"]))
            self.n_feat += H
            if cfg["block_readout"]:
                self.blk_w = nn.Parameter(torch.zeros(K, K, H))

    def assignment(self):
        if self.pool == "learn":
            return torch.softmax(self.P / self.cfg["tau"], -1)
        return self.S_fixed

    @torch.no_grad()
    def precompute(self, Dm, m):
        """Data-only inputs of this branch (fixed assignment), so seg_layers=0 models skip all 73 x 73 work."""
        Bm, nc, den = dom_contacts(Dm, m, self.S_fixed, self.cfg["dom_rel_cut"])
        out = dict(Bm=Bm, nc=nc, den=den)
        if self.cfg["block"]:
            Zb, Mb = self.raw_blocks(Dm, m)
            out.update(Zb=Zb.half(), Mb=Mb.bool())
        return out

    def raw_blocks(self, Dm, m):
        w, K = self.cfg["win"], self.K
        s = self.cfg.get("stride") or w
        pm = (m[:, :, None] & m[:, None, :]).float()
        C = len(self.cfg["blk_ch"])
        Z = (channels(Dm, self.cfg["blk_ch"]) - self.pz_mu) / self.pz_sd * pm[:, None]
        pad = (K - 1) * s + w - N
        Z, pm2 = F.pad(Z, (0, pad, 0, pad)), F.pad(pm, (0, pad, 0, pad))
        # (B,C,K,K,w,w) -> (B,K,K,C*w*w)
        Zb = Z.unfold(2, w, s).unfold(3, w, s).permute(0, 2, 3, 1, 4, 5).reshape(-1, K, K, C * w * w)
        return Zb, pm2.unfold(1, w, s).unfold(2, w, s).reshape(-1, K, K, w * w)

    def block_edges(self, Dm, m, pre=None):
        """Edge embeddings E (B,K,K,H) of every window pair from its full w x w block of z-scored soft contacts."""
        Zb, Mb = (pre["Zb"].float(), pre["Mb"].float()) if pre is not None else self.raw_blocks(Dm, m)
        if self.training and self.cfg["in_drop"]:
            Zb = F.dropout(Zb, self.cfg["in_drop"])
        E = self.blk_enc(torch.cat([Zb, Mb], -1))
        if self.pair_emb is not None:
            E = E + self.pair_emb[None]
        E = (E + E.transpose(1, 2)) / 2
        pw = (Mb.sum(-1) > 0).float()
        return F.elu(E) * pw[..., None], pw

    def forward(self, h, Dm, m, pre=None):
        cfg, mf = self.cfg, m.float()
        S = self.assignment()
        Bm, nc, den = (pre["Bm"], pre["nc"], pre["den"]) if pre is not None else dom_contacts(Dm, m, S, cfg["dom_rel_cut"])
        qmask = nc > 0.5
        Bz = (Bm - self.b_mu) / self.b_sd * (den[..., None] > 1e-3)
        St = S[None] * mf[..., None]
        u = torch.einsum("bic,bih->bch", St, h) / nc.clamp(min=1e-3)[..., None]
        diag = torch.diagonal(Bz, dim1=1, dim2=2).transpose(1, 2)
        u = (u + self.dom_emb.weight[None] + self.diag_lin(diag)) * qmask[..., None]
        feats, logit, E = [], 0.0, None
        if cfg["block"]:
            E, pw = self.block_edges(Dm, m, pre)
        for li, layer in enumerate(self.dom_layers):
            u = F.dropout(layer(u, Bz, qmask, E), cfg["dropout"], self.training) * qmask[..., None]
            if cfg["block"] and cfg["edge_upd"]:
                ui, uj = u[:, :, None], u[:, None, :]
                E = E + self.e_upd[li](torch.cat([E, ui + uj, ui * uj], -1)) * pw[..., None]
        if cfg["block"]:  # (after the loop: E may have been updated by edge_upd; identical otherwise)
            feats.append((E * pw[..., None]).sum((1, 2)) / pw.sum((1, 2))[:, None])
            if cfg["block_readout"]:
                logit = logit + (E * self.blk_w[None] * pw[..., None]).sum((1, 2, 3)) / pw.sum((1, 2))
        q = nc / nc.sum(1, keepdim=True)
        feats.insert(0, (q[..., None] * u).sum(1))
        if cfg["dom_readout"]:
            logit = logit + (q * (u * self.dom_w[None]).sum(-1)).sum(1)
        if cfg["dpair"]:
            logit = logit + (Bz * self.dpair_w[None]).sum((1, 2, 3)) / self.K
        back = None
        if cfg["unet"]:  # unpool domain context back to segments
            back = torch.einsum("ic,bch->bih", S, u)
        return feats, logit, back, S


def pad_cols(S, K):
    return torch.cat([S, torch.zeros(N, K - S.shape[1])], 1) if S.shape[1] < K else S[:, :K]


def dom_contacts(Dm, m, S, cuts):
    """(B,K,K,R) mean soft contact between / within domains over present pairs i != j, n_c (B,K), pair counts."""
    St = S[None] * m[..., None].float()
    pm = (m[:, :, None] & m[:, None, :]).float() * (1 - torch.eye(N, device=Dm.device))[None]
    den = torch.einsum("bic,bij,bjd->bcd", St, pm, St)
    Bs = [torch.einsum("bic,bij,bjd->bcd", St, soft(Dm, c) * pm, St) / den.clamp(min=1e-3) for c in cuts]
    return torch.stack(Bs, -1), St.sum(1), den


class HierGNN(nn.Module):
    def __init__(self, cfg, n_in, branch_inputs):
        super().__init__()
        self.cfg = cfg
        H = cfg["hidden"]
        R = len(cfg["rel_cut"]) + int(cfg["chain"])
        self.enc = nn.Sequential(nn.Linear(n_in + (N if cfg["contact_rows"] else 0), H), nn.ELU(), nn.Linear(H, H))
        self.seg_emb = nn.Embedding(N, H)
        nn.init.normal_(self.seg_emb.weight, std=0.1)
        self.seg_layers = nn.ModuleList(SegLayer(H, R) for _ in range(cfg["seg_layers"]))
        self.branches = nn.ModuleList(DomainBranch(bc, H, S, st) for bc, (S, st) in zip(branch_cfgs(cfg), branch_inputs))
        nh = H + sum(b.n_feat for b in self.branches)
        if cfg["unet"]:
            self.up = nn.Linear(H * (1 + len(self.branches)), H)
        if cfg["seg_readout"]:
            self.seg_w = nn.Parameter(torch.zeros(N, H))
        self.head = nn.Linear(nh, 1)
        if cfg["aux"]:  # deep supervision: one head per level
            self.aux_heads = nn.ModuleList(nn.Linear(H if i == 0 else b.n_feat, 1)
                                           for i, b in enumerate([None] + list(self.branches)))

    def forward(self, geo, m, Dm, return_aux=False, pre=None):
        cfg = self.cfg
        mf = m.float()
        x = geo if cfg.get("use_geo", True) else torch.zeros_like(geo)
        if cfg["contact_rows"]:
            x = torch.cat([geo, soft(Dm, 238.0) * mf[:, None, :] * mf[..., None]], -1)
        if self.training and cfg["in_drop"]:
            x = F.dropout(x, cfg["in_drop"])
        h = (self.enc(x) + (self.seg_emb.weight[None] if cfg.get("seg_id", True) else 0.0)) * mf[..., None]
        if self.seg_layers:
            pm = (m[:, :, None] & m[:, None, :]).float()
            sep = (torch.arange(N, device=Dm.device)[:, None] - torch.arange(N, device=Dm.device)[None]).abs()
            A = [soft(Dm, c) * pm * (sep > 1) for c in cfg["rel_cut"]]
            if cfg["chain"]:
                A.append(pm * ((sep >= 1) & (sep <= 2)).float())
            A = torch.stack(A, 1)
        for layer in self.seg_layers:
            h = F.dropout(layer(h, A, m), cfg["dropout"], self.training) * mf[..., None]
        n = mf.sum(1, keepdim=True)
        logit, aux, levels, backs = 0.0, {"S": []}, [], []
        for bi, br in enumerate(self.branches):
            f, lo, back, S = br(h, Dm, m, None if pre is None else pre[bi])
            levels.append(f)
            logit = logit + lo
            backs.append(back)
            aux["S"].append(S)
        if cfg["unet"] and self.branches:
            h = F.elu(self.up(torch.cat([h] + backs, -1))) * mf[..., None]
        seg_feat = h.sum(1) / n
        feats = [seg_feat] + [x_ for f in levels for x_ in f]
        if cfg["seg_readout"]:
            logit = logit + (h * self.seg_w[None]).sum(-1).sum(1) / n.squeeze(1)
        g = F.dropout(F.elu(torch.cat(feats, -1)), cfg["dropout"], self.training)
        logit = logit + self.head(g).squeeze(-1)
        if cfg["aux"] and self.training:
            lv = [seg_feat] + [torch.cat(f, -1) for f in levels]
            aux["level_logits"] = [hd(F.dropout(F.elu(v), cfg["dropout"], True)).squeeze(-1)
                                   for hd, v in zip(self.aux_heads, lv)]
        return (logit, aux) if return_aux else logit


# --------------------------------------------------------------------------------------------------- training
def domain_stats(S, train, cuts):
    """Train-split mean / std of every domain-contact entry (for z-scoring)."""
    mus, sq, cnt = 0, 0, 0
    with torch.no_grad():
        for i in range(0, len(train["y"]), 512):
            Bm, _, den = dom_contacts(train["D"][i:i + 512], train["mask"][i:i + 512], S, cuts)
            w = (den > 1e-3).float()[..., None]
            mus = mus + (Bm * w).sum(0)
            sq = sq + (Bm ** 2 * w).sum(0)
            cnt = cnt + w.sum(0)
    mu = mus / cnt.clamp(min=1)
    sd = (sq / cnt.clamp(min=1) - mu ** 2).clamp(min=1e-6).sqrt()
    return mu, sd + 1e-3


def branch_stats(bc, tr):
    """(fixed assignment or None, [domain mu, sd, (pair mu, sd if block), (bounds if ins)]) from TRAINING traces only."""
    extra = []
    if bc["pool"] == "win":
        S = window_assign(bc["win"], bc.get("stride"))
    elif bc["pool"] == "ins":
        S, bounds = insulation_assign(tr, bc["ins_w"])
        extra = [bounds]
    else:  # learned: stats of the window prior, pooled to one value per relation
        S = pad_cols(window_assign(math.ceil(N / bc["K"])), bc["K"])
    mu, sd = domain_stats(S, tr, bc["dom_rel_cut"])
    if bc["pool"] == "learn":
        mu = mu.mean((0, 1)).expand(bc["K"], bc["K"], -1).clone()
        sd = sd.mean((0, 1)).expand(bc["K"], bc["K"], -1).clone()
        S = None
    st = [mu, sd]
    if bc["block"]:
        M = tr["mask"].float()
        P = M[:, :, None] * M[:, None]
        cnt = P.sum(0).clamp(min=1)
        pmu, psd = [], []
        for c in bc["blk_ch"]:
            Sx = channels(tr["D"], [c])[:, 0]
            mu_c = (Sx * P).sum(0) / cnt
            pmu.append(mu_c)
            psd.append((((Sx - mu_c) ** 2) * P).sum(0).div(cnt).sqrt() + 1e-2)
            del Sx
        st += [torch.stack(pmu), torch.stack(psd)]
    return S, st + extra


def take(pre, idx):
    return None if pre is None else [{k: v[idx] for k, v in p.items()} for p in pre]


def can_fast(cfg):
    return (cfg["seg_layers"] == 0 and not cfg["contact_rows"] and not cfg["node_drop"] and not cfg["jitter"]
            and all(b["pool"] != "learn" for b in branch_cfgs(cfg)))


@torch.no_grad()
def precompute(model, d):
    parts = [[br.precompute(d["D"][i:i + 512], d["mask"][i:i + 512]) for br in model.branches]
             for i in range(0, len(d["y"]), 512)]
    return [{k: torch.cat([p[bi][k] for p in parts]) for k in parts[0][bi]} for bi in range(len(model.branches))]


@torch.no_grad()
def predict(model, d, pre=None):
    model.eval()
    sl = lambda i: slice(i, i + 512)
    return torch.cat([model(d["geo"][sl(i)], d["mask"][sl(i)], None if pre is not None else d["D"][sl(i)],
                            pre=take(pre, sl(i))) for i in range(0, len(d["y"]), 512)]).cpu().numpy()


def to_device(dat, device):
    return {k: {kk: (vv.to(device) if torch.is_tensor(vv) else vv) for kk, vv in dat[k].items()}
            for k in ("train", "val", "test")}


def train_one(cfg, dat, init_seed, log, device="cpu"):
    torch.manual_seed(init_seed)
    np.random.seed(init_seed)
    tr = dat["train"]
    info, branch_inputs = {}, []
    for bc in branch_cfgs(cfg):
        S, st = branch_stats(bc, tr)
        if bc["pool"] == "ins":
            info.setdefault("bounds", []).append(st.pop())
        branch_inputs.append((S, st))
    model = HierGNN(cfg, tr["geo"].shape[-1], branch_inputs)
    model = model.to(device)
    dat = to_device(dat, device) if device != "cpu" else dat
    tr = dat["train"]
    params = [p for n_, p in model.named_parameters()]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["wd"])
    y = tr["y"]
    pre = {k: precompute(model, dat[k]) for k in ("train", "val", "test")} if can_fast(cfg) else \
        {k: None for k in ("train", "val", "test")}
    best, bad, best_state, best_ep, hist = -1, 0, None, 0, []
    ema_model = copy.deepcopy(model) if cfg["ema"] else None
    ntr = len(y)
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        t0 = time.time()
        perm = torch.randperm(ntr).to(device)
        for i in range(0, ntr, cfg["batch"]):
            b = perm[i:i + cfg["batch"]]
            if len(b) < 2:
                continue
            gb, mb, Db = tr["geo"][b], tr["mask"][b], (None if pre["train"] is not None else tr["D"][b])
            if cfg["node_drop"]:  # drop random present segments (train-time augmentation, label-independent)
                mb = mb & (torch.rand(mb.shape, device=mb.device) >= cfg["node_drop"])
                gb = gb * mb[..., None]
                Db = Db * (mb[:, :, None] & mb[:, None, :])
            if cfg["jitter"]:  # multiplicative log-normal noise on distances
                r = torch.randn_like(Db).triu(1)
                Db = Db * torch.exp(cfg["jitter"] * (r + r.transpose(1, 2)))
            logit, aux = model(gb, mb, Db, return_aux=True, pre=take(pre["train"], b))
            loss = F.binary_cross_entropy_with_logits(logit, y[b])
            if cfg["aux"]:
                loss = loss + cfg["aux"] * sum(F.binary_cross_entropy_with_logits(lo, y[b]) for lo in aux["level_logits"])
            for br, S in zip(model.branches, aux["S"]):
                if br.cfg["dpair"]:
                    loss = loss + cfg["dpair_l2"] * (br.dpair_w ** 2).sum()
                if br.pool == "learn":
                    if cfg["ent"]:
                        loss = loss + cfg["ent"] * (-(S * (S + 1e-9).log()).sum(-1).mean())
                    if cfg["smooth"]:
                        loss = loss + cfg["smooth"] * ((S[1:] - S[:-1]) ** 2).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if ema_model is not None:
                with torch.no_grad():
                    for pe, p_ in zip(ema_model.parameters(), model.parameters()):
                        pe.mul_(cfg["ema"]).add_(p_, alpha=1 - cfg["ema"])
                    for be, b_ in zip(ema_model.buffers(), model.buffers()):
                        be.copy_(b_)
        evm = ema_model if ema_model is not None else model
        val = roc_auc_score(dat["val"]["y"].cpu().numpy(), predict(evm, dat["val"], pre["val"]))
        hist.append(round(val, 4))
        log(f"  ep {ep:2d} loss {loss.item():.4f} val {val:.4f} ({time.time() - t0:.1f}s)")
        if val > best:
            best, bad, best_ep, best_state = val, 0, ep, copy.deepcopy(evm.state_dict())
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    out = {k: predict(model, dat[k], pre[k]) for k in ("train", "val", "test")}
    info["S_argmax"] = [br.assignment().argmax(1).tolist() for br in model.branches if br.pool == "learn"]
    return out, dict(best_epoch=best_ep, hist=hist, **info)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rep", default=None, help="held-out test replicate, e.g. rep3")
    p.add_argument("--hp", default=None, help="JSON overrides")
    p.add_argument("--name", default=None)
    p.add_argument("--save", action="store_true", help="write a run dir with predictions (final runs)")
    p.add_argument("--device", default="cpu", help="cpu or mps (mps was slower than cpu on the shared machine)")
    a = p.parse_args()
    cfg = load_config(a.config, json.loads(a.hp) if a.hp else None)
    name = a.name or a.config
    tag = a.rep if a.rep else f"s{a.seed}"
    dat = D.load(a.seed, a.rep)
    print(name, tag, json.dumps(cfg), flush=True)
    t0 = time.time()
    logits, infos = [], []
    for i in range(cfg["inits"]):
        lo, info = train_one(cfg, dat, 1000 * a.seed + i + cfg["init_offset"], lambda s: print(s, flush=True), a.device)
        logits.append(lo)
        infos.append(info)
    # average logits over inits after z-scoring each by its own val logits (no labels)
    avg = {}
    for k in ("train", "val", "test"):
        avg[k] = np.mean([(lo[k] - lo["val"].mean()) / lo["val"].std() for lo in logits], 0) if len(logits) > 1 \
            else logits[0][k]
    metrics = {k: evaluate(dat[k]["meta"], avg[k]) for k in ("train", "val", "test")}
    rec = dict(name=name, tag=tag, cfg=cfg, device=a.device, time=round(time.time() - t0), infos=infos,
               **{k: metrics[k] for k in metrics})
    print(f"RESULT {name} {tag} train {metrics['train']['trace_auc']:.4f} val {metrics['val']['trace_auc']:.4f} "
          f"epochs {[i['best_epoch'] for i in infos]} {rec['time']}s", flush=True)
    pdir = HERE / "cache" / "preds"  # raw logits of every run (val-based init averaging / ensembling later)
    pdir.mkdir(parents=True, exist_ok=True)
    np.savez(pdir / f"{name}_{tag}.npz", **{f"{k}_{i}": lo[k] for i, lo in enumerate(logits) for k in lo})
    with open(HERE / "results.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    if a.save:
        out = HERE / "runs" / f"{name}_{tag}"
        out.mkdir(parents=True, exist_ok=True)
        for k in ("val", "test"):
            meta = dat[k]["meta"].copy()
            meta["logit"] = avg[k]
            meta[KEYS_ORDER].to_csv(out / f"{k}_predictions.csv", index=False)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
        (out / "config.json").write_text(json.dumps(dict(cfg, seed=a.seed, rep=a.rep, name=name), indent=2))


if __name__ == "__main__":
    main()
