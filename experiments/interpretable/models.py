"""Re-implementation of the interpretable model's AdditivePairwise (original code: chromatin/model.py +
chromatin/pairwise.py), written dense over a padded slot layout instead of the original compressed pair-row packing.

The original packs each trace as rows of ordered pairs: every contact pair (i, j) is its own row, and the non-contact /
diagonal pairs are grouped by (relation, deg_i, deg_j, common neighbours) with a multiplicity ("mass" = count / n^2).
The 9-column path-count basis of a row depends only on that key, so the grouping is lossless; summing mass-weighted
pair states equals the mean over all n^2 ordered pairs, which is what this dense version computes.

Per ordered pair (i, j) of the trace's present loci, r_ij in {0 self, 1 contact, 2 other}:
    basis_ij[a, b] = #{k : r_ik = a and r_kj = b}          (k over all n loci; rows sum to n)
    message_ij     = basis_ij @ (left (x) right) / sqrt(n)   (left, right: (3, width), randn * 0.25)
    local_ij       = skip[r_ij] + [r_ij = 1] * contact_ids[{i, j}]  (contact_ids zero-initialised, unordered pair)
    h_ij           = SiLU(Linear(SiLU(Linear([local || message]))))
    score          = readout(BatchNorm1d(affine=False)((1/n^2) sum_ij h_ij))
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

N_BINS = 73


class AdditivePairwise(nn.Module):
    def __init__(self, width=16, n=N_BINS):
        super().__init__()
        self.n = n
        # same parameter creation order as the original __init__
        self.skip = nn.Embedding(3, width)
        self.left = nn.Parameter(torch.randn(3, width) * 0.25)
        self.right = nn.Parameter(torch.randn(3, width) * 0.25)
        # Original: Embedding(n(n-1)/2 + 1, width, padding_idx=0), zero init; index hi*(hi-1)/2 + lo + 1 for lo < hi
        self.contact_ids = nn.Embedding(n * (n - 1) // 2 + 1, width, padding_idx=0)
        nn.init.zeros_(self.contact_ids.weight)
        self.pair = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.norm = nn.BatchNorm1d(width, affine=False)
        self.readout = nn.Linear(width, 1)

    def pooled(self, M, A, bins):
        """Same function as pooled_reference, computed faster: the first pair Linear is folded into the (linear)
        local and message terms, the 9 path counts are written in closed form from C, C @ C and degrees, and the
        contact-pair embedding is evaluated only at contacts. (B, T) M, (B, T, T) A, (B, T) bins -> (B, width)."""
        B, T = M.shape
        Mf = M.float()
        pm = Mf[:, :, None] * Mf[:, None, :]
        n = Mf.sum(1).clamp(min=1)
        eye = torch.eye(T, device=M.device)
        with torch.no_grad():
            I = eye * pm
            C = A.float()
            O = pm - I - C
            CC = torch.matmul(C, C)                                                # common contacts (k != i, j)
            deg = C.sum(-1)
            di, dj = deg[:, :, None] * pm, deg[:, None, :] * pm
            CO = di - C - CC                                                       # k: r_ik = 1, r_kj = 2
            OC = dj - C - CC
            OO = n[:, None, None] * pm - I - 2 * C - 2 * O - CC - CO - OC          # rows of the basis sum to n
            # basis order (a, b) row-major over (self, contact, other): k = i gives (0, r_ij), k = j gives (r_ij, 0)
            basis = torch.stack([I, C, O, C, CC, CO, O, OC, OO], -1) / n.sqrt()[:, None, None, None]
            X = torch.cat([torch.stack([I, C, O], -1), basis], -1)                 # (B, T, T, 12)
        w1 = self.pair[0].weight                                                   # (w, 2w) acting on [local || msg]
        wd = self.skip.weight.shape[1]
        kern = (self.left[:, None] * self.right[None]).reshape(9, -1)
        Wx = torch.cat([self.skip.weight @ w1[:, :wd].T, kern @ w1[:, wd:].T], 0)  # (12, w) after the first Linear
        pre = X @ Wx + self.pair[0].bias
        b_, i_, j_ = torch.nonzero(A, as_tuple=True)
        lo, hi = torch.minimum(bins[b_, i_], bins[b_, j_]), torch.maximum(bins[b_, i_], bins[b_, j_])
        cvec = self.contact_ids(hi * (hi - 1) // 2 + lo + 1) @ w1[:, :wd].T       # (E, w)
        flat = (b_ * T + i_) * T + j_
        pre = pre.reshape(B * T * T, -1).index_add(0, flat, cvec).reshape(B, T, T, -1)
        h = F.silu(self.pair[2](F.silu(pre))) * pm[..., None]
        return h.sum((1, 2)) / (n ** 2)[:, None]

    def pooled_reference(self, M, A, bins):
        """Literal version (slow). M (B, T) bool present, A (B, T, T) bool contacts, bins (B, T) locus index -> (B, width) mean pair state."""
        B, T = M.shape
        Mf = M.float()
        pm = Mf[:, :, None] * Mf[:, None, :]
        n = Mf.sum(1).clamp(min=1)
        eye = torch.eye(T, device=M.device)
        Af = A.float()
        R = torch.stack([eye * pm, Af, pm * (1 - eye) - Af], 1)                   # (B, 3, T, T) one-hot relation
        basis = torch.matmul(R[:, :, None], R[:, None, :]).reshape(B, 9, T, T)    # row-major (a, b)
        kern = (self.left[:, None] * self.right[None]).reshape(9, -1)              # (9, w)
        msg = torch.einsum("bxij,xw->bijw", basis, kern) / n.sqrt()[:, None, None, None]
        local = torch.einsum("brij,rw->bijw", R, self.skip.weight)
        lo = torch.minimum(bins[:, :, None], bins[:, None, :])
        hi = torch.maximum(bins[:, :, None], bins[:, None, :])
        pid = torch.where(A, hi * (hi - 1) // 2 + lo + 1, torch.zeros_like(hi))     # 0 = padding row (zero, frozen)
        local = local + self.contact_ids(pid)
        h = self.pair(torch.cat([local, msg], -1)) * pm[..., None]
        return h.sum((1, 2)) / (n ** 2)[:, None]

    def forward(self, M, A, bins):
        return self.readout(self.norm(self.pooled(M, A, bins))).squeeze(-1)
