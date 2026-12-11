"""Rotation-invariant geometric node features (train.py --geo), computed from each trace's own coordinates only.

Per node v at segment b_v (distances in nm, d = 3D distance, contacts = d < contact_nm and |i - j| > 1):
  dist_off{-2,-1,+1,+2}  log distance to segment b_v + off, if the trace has it (+ presence flag)
  chain_prev/next        log distance to the previous / next present node, and log1p of the segment gap
  bend                   cosine of the angle (prev - v, next - v) (+ chain-end flag)
  dens{150,250,400}      log1p number of other nodes within r nm
  centroid, trace_rg     distance to the trace centroid and trace radius of gyration (/ scale)
  ins_span               contacts (a, c) with a < v < c: log1p count and fraction of spanning pairs
  ins_w{2..12}           insulation in a +-w window: contact fraction and mean log distance between the w segments
                         up-stream and the w down-stream of v
  lrg_w{2,4,8}           radius of gyration of the nodes within w segments (/ scale)
  degree, contact_range  log1p contact degree, mean log genomic separation of the node's contacts
  rw_c{2..8}, rw_cc{2..8}  random-walk return probabilities on the contact graph and on contacts + chain
Nothing here is fitted. ``Standardiser`` z-scores with training-node statistics and adds missing-value flags.
"""
import numpy as np
import torch

OFFSETS = (-2, -1, 1, 2)
RADII = (150.0, 250.0, 400.0)
INS_W = (2, 3, 4, 6, 8, 12)
LRG_W = (2, 4, 8)
RW_K = tuple(range(2, 9))


def _logd(d):
    return np.log(np.maximum(d, 1.0))


def _rw_diag(A, ks):
    deg = A.sum(1)
    M = np.divide(A, deg[:, None], out=np.zeros_like(A), where=deg[:, None] > 0)
    out, P = [], np.eye(len(A))
    for k in range(1, max(ks) + 1):
        P = P @ M
        if k in ks:
            out.append(np.diag(P).copy())
    return np.stack(out, 1)


def node_features(pos, bins, scale, contact_nm=238.0):
    """(n, 52) raw features, NaN where undefined, and their names. ``pos`` in graph units (pos * scale = nm)."""
    P, b = pos.astype(np.float64) * scale, bins.astype(np.int64)
    n = len(b)
    D = np.linalg.norm(P[:, None] - P[None], axis=-1)
    sep = np.abs(b[:, None] - b[None])
    C = (D < contact_nm) & (sep > 1)
    cols, names = [], []

    def add(name, v):
        cols.append(np.asarray(v, dtype=np.float64))
        names.append(name)

    lut = np.full(b.max() + 5, -1)
    lut[b] = np.arange(n)
    for off in OFFSETS:
        q = b + off
        j = np.where((q >= 0) & (q < len(lut)), lut[np.clip(q, 0, len(lut) - 1)], -1)
        has = j >= 0
        add(f"dist_off{off:+d}", np.where(has, _logd(D[np.arange(n), np.where(has, j, 0)]), np.nan))
        add(f"has_off{off:+d}", has)

    prev_d, next_d, prev_g, next_g = (np.full(n, np.nan) for _ in range(4))
    prev_d[1:] = _logd(D[np.arange(1, n), np.arange(n - 1)])
    prev_g[1:] = np.log1p(b[1:] - b[:-1])
    next_d[:-1], next_g[:-1] = prev_d[1:], prev_g[1:]
    for name, v in (("chain_prev_d", prev_d), ("chain_next_d", next_d), ("chain_prev_gap", prev_g),
                    ("chain_next_gap", next_g)):
        add(name, v)
    bend = np.full(n, np.nan)
    u, w = P[:-2] - P[1:-1], P[2:] - P[1:-1]
    bend[1:-1] = (u * w).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1) + 1e-9)
    add("bend", bend)
    add("is_end", np.isnan(bend))

    for r in RADII:
        add(f"dens{int(r)}", np.log1p((D < r).sum(1) - 1))
    cen = np.linalg.norm(P - P.mean(0), axis=1)
    add("centroid", cen / scale)
    add("trace_rg", np.full(n, np.sqrt((cen ** 2).mean()) / scale))

    idx = np.arange(n)
    L, R = (idx[None] < idx[:, None]).astype(float), (idx[None] > idx[:, None]).astype(float)
    span = ((L @ C.astype(float)) * R).sum(1)
    tot = ((L @ (sep > 1).astype(float)) * R).sum(1)
    add("ins_span_cnt", np.log1p(span))
    add("ins_span_frac", np.divide(span, tot, out=np.full(n, np.nan), where=tot > 0))

    logD, K = _logd(D), (D < contact_nm).astype(float)
    for wdw in INS_W:
        U = ((b[None] < b[:, None]) & (b[None] >= b[:, None] - wdw)).astype(float)
        Dn = ((b[None] > b[:, None]) & (b[None] <= b[:, None] + wdw)).astype(float)
        tot = U.sum(1) * Dn.sum(1)
        add(f"ins_w{wdw}_frac", np.divide(((U @ K) * Dn).sum(1), tot, out=np.full(n, np.nan), where=tot > 0))
        add(f"ins_w{wdw}_logd", np.divide(((U @ logD) * Dn).sum(1), tot, out=np.full(n, np.nan), where=tot > 0))

    sq = (P ** 2).sum(1)
    for wdw in LRG_W:
        M = (np.abs(b[None] - b[:, None]) <= wdw).astype(float)
        cnt = M.sum(1)
        rg2 = (M @ sq) / cnt - (((M @ P) / cnt[:, None]) ** 2).sum(1)
        add(f"lrg_w{wdw}", np.sqrt(np.maximum(rg2, 0)) / scale)

    deg = C.sum(1)
    add("degree", np.log1p(deg))
    add("contact_range", np.divide(np.where(C, np.log(np.maximum(sep, 1)), 0).sum(1), deg,
                                   out=np.full(n, np.nan), where=deg > 0))

    A = C.astype(float)
    chain = np.zeros((n, n))
    chain[np.arange(n - 1), np.arange(1, n)] = 1
    for name, adj in (("rw_c", A), ("rw_cc", np.maximum(A, chain + chain.T))):
        rw = _rw_diag(adj, RW_K)
        for t, k in enumerate(RW_K):
            add(f"{name}{k}", rw[:, t])
    return np.stack(cols, 1), names


class Standardiser:
    """z-score with the NaN-aware mean and std of training nodes; NaN -> 0 (the training mean) plus a missing flag
    for every column that has NaNs in training."""

    def fit(self, graphs):
        X = torch.cat([g.geo for g in graphs]).numpy()
        self.mean, self.std = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-6
        self.nan_cols = np.flatnonzero(np.isnan(X).any(0))
        return self

    def transform(self, graphs):
        for g in graphs:
            X = g.geo.numpy()
            Z = np.concatenate([np.nan_to_num((X - self.mean) / self.std), np.isnan(X[:, self.nan_cols])], 1)
            g.geo = torch.tensor(Z, dtype=torch.float)
        return graphs


def add_geometry(data, info, contact_nm=238.0):
    """Attach the standardised features as ``g.geo`` to every graph (in place); returns the number of node inputs."""
    for graphs, _ in data.values():
        for g in graphs:
            f, _ = node_features(g.pos.numpy(), g.bin.numpy(), info["scale"], contact_nm)
            g.geo = torch.tensor(f, dtype=torch.float)
    st = Standardiser().fit(data["train"][0])
    for graphs, _ in data.values():
        st.transform(graphs)
    return data["train"][0][0].geo.shape[1]
