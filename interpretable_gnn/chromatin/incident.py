"""A symmetric pairwise layer that propagates the ID embeddings of contacting loci."""
from functools import lru_cache

import numpy as np
import torch
from scipy.spatial.distance import cdist

from .parameters import AdditivePairwise
from .io import CONTACT_THRESHOLD_NM


def neighbor_graph(coords, i, shared):
    ids, xyz = coords[i]
    loc = np.searchsorted(ids, shared)
    assert np.array_equal(ids[loc], shared)
    a = (cdist(xyz[loc], xyz[loc]) < CONTACT_THRESHOLD_NM) & (abs(shared[:, None]-shared) > 1)
    return pack_neighbors(shared, a)


@lru_cache(maxsize=80)
def upper(n):
    return np.triu_indices(n)


def pack_neighbors(ids, adjacency):
    """Store upper-triangle targets, leg contacts, and pairs of contacts sharing a node.

    One representative each suffices for isolated-node diagonals and off-diagonals.
    Their multiplicities in the original ordered n*n trace are retained.
    """
    ids, a = np.asarray(ids), np.asarray(adjacency, dtype=bool)
    n = len(ids)
    if not n or a.shape != (n, n) or a.diagonal().any() or not np.array_equal(a, a.T):
        raise ValueError("Expected a nonempty undirected simple graph")
    active = np.flatnonzero(a.any(1))
    isolated = n-len(active)
    v = len(active)+int(isolated > 0)
    ii, jj = upper(v)
    flat = np.zeros((v, v), dtype=np.int64)
    flat[ii,jj] = flat[jj,ii] = np.arange(len(ii))
    mass = np.where(ii==jj, 1, 2)
    if isolated:
        mass = np.where(jj == v-1, np.where(ii==jj, isolated, 2*isolated), mass)
    diag = np.flatnonzero(ii == jj)
    # An extra target stands for all distinct isolated-isolated pairs.
    if isolated > 1:
        ii, jj = np.r_[ii, v-1], np.r_[jj, v-1]
        mass = np.r_[mass, isolated*(isolated-1)]
    assert mass.sum() == n*n
    ei, ej = np.where(np.triu(a[np.ix_(active, active)], 1))
    p, q = ids[active[ei]], ids[active[ej]]
    pid = np.maximum(p,q)*(np.maximum(p,q)-1)//2 + np.minimum(p,q)+1
    edge_target = flat[ei,ej]
    # For k=i=j the squared contact offset contributes to each endpoint diagonal.
    e = np.arange(len(ei))
    end = np.r_[ei,ej]
    near = np.r_[ej,ei]
    en = np.r_[e,e]
    t, l, r = [flat[end,end]], [en], [en]
    order = np.argsort(end)
    for idx in np.split(order, np.cumsum(np.bincount(end, minlength=v))[:-1]):
        if len(idx)<2:
            continue
        u, w = upper(len(idx)-1)
        left, right = idx[u], idx[w+1]
        t.append(flat[near[left],near[right]])
        l.append(en[left])
        r.append(en[right])
    # Use integer arrays until collation to keep the per-trace storage compact.
    return (v, n, ii, jj, diag, mass, ei, ej, edge_target, pid,
            np.concatenate(t), np.concatenate(l), np.concatenate(r))


def collate_neighbors(graphs):
    v,n,i,j,diag,mass,ei,ej,et,pid,t,l,r = zip(*graphs)
    count = np.array([len(a) for a in i])
    edge_count = np.array([len(a) for a in ei])
    def cat(xs, sizes=None):
        if sizes is not None:
            offsets = np.cumsum(np.asarray((0, *sizes[:-1]), dtype=np.int64))
            xs = [x+o for x,o in zip(xs,offsets)]
        return torch.from_numpy(np.concatenate(xs))
    graph = torch.from_numpy(np.repeat(np.arange(len(graphs)), count))
    n = torch.tensor(n, dtype=torch.float32)
    w = cat(mass).float()/n[graph].square()
    return (sum(v), n, graph, w, cat(i,v), cat(j,v), cat(diag,count), cat(ei,v),
            cat(ej,v), cat(et,count), cat(pid), cat(t,count), cat(l,edge_count), cat(r,edge_count))


class NeighborPairwise(AdditivePairwise):
    """x_ij = S @ t_ij + e_ij; each message leg uses v_ij = W @ t_ij + e_ij.

    t_ij is one-hot in the order (self, edge, nonedge); e_ij is zero unless
    the pair is an edge. The optional propagate_ids=False ablation omits e_ij
    from message legs only. The main model uses propagate_ids=True.
    """
    def __init__(self, width=16, n=73, *, propagate_ids=True, incident_only=False):
        super().__init__(width, n, share_message_weights=True)
        self.propagate_ids = propagate_ids
        self.incident_only = incident_only

    @property
    def S(self):
        """Local relation matrix [width, 3], viewed in the figure's column convention."""
        return self.skip.weight.T

    @property
    def W(self):
        """Message relation matrix [width, 3], shared by both legs of a path."""
        return self.left.T

    def components(self, batch):
        v,n,g,mass,i,j,diag,ei,ej,et,pid,path_target,l,r = batch
        # A one-hot multiply selects a column: for an edge, W @ (0,1,0) = W[:,1].
        # Select the three columns once instead of allocating a one-hot per pair.
        self_x, edge_x, nonedge_x = self.S.unbind(dim=1)
        self_w, contact_w, other = self.W.unbind(dim=1)
        d = self_w-other
        e = self.contact_ids(pid)
        delta = (contact_w-other).expand_as(e)
        if self.propagate_ids:
            delta = delta+e
        # Write the leg matrix as a constant 'other' background plus sparse offsets.
        # Its channelwise square is exactly sum_k phi(i,k)*phi(k,j).
        if self.incident_only:
            # Sum a contact leg times 'other' for each endpoint. For common
            # contacts replace their two one-sided terms by the single product.
            legs = delta + other
            row = e.new_zeros(v, e.size(-1)).index_add_(0, ei, legs).index_add_(0, ej, legs)*other
            msg = row[i]+row[j]
            msg.index_add_(0, path_target, delta[l]*delta[r]-other.square())
            # k=i and k=j qualify only for a contacting target pair.
            msg.index_add_(0, et, 2*d*legs)
        else:
            row = e.new_zeros(v, e.size(-1)).index_add_(0, ei, delta).index_add_(0, ej, delta)
            row = row * other
            bg = n[:,None]*other.square() + 2*d*other
            msg = bg[g]+row[i]+row[j]
            msg.index_add_(0, diag, d.square().expand(len(diag),-1))
            msg.index_add_(0, et, 2*d*delta)
            msg.index_add_(0, path_target, delta[l]*delta[r])
        msg = msg / n.sqrt()[g, None]
        local = nonedge_x.expand(len(i),-1).clone()
        local.index_copy_(0,diag,self_x.expand(len(diag),-1))
        local.index_copy_(0,et,edge_x+e)
        return local, msg

    @torch.no_grad()
    def path_terms(self, ids, adjacency, first, second):
        """One pre-MLP message vector per observed intermediate locus in input order.

        first/second denote locus IDs in the numbering supplied by the caller.
        Sum the rows to recover the message into that target; these are not logit terms.
        """
        ids = np.asarray(ids)
        a = np.asarray(adjacency, dtype=bool)
        index = {int(locus): ix for ix, locus in enumerate(ids)}
        if len(index) != len(ids) or first not in index or second not in index:
            raise ValueError("Expected unique locus IDs and two observed target loci")
        locus = torch.as_tensor(ids, dtype=torch.long, device=self.left.device)
        def legs(endpoint):
            k = index[endpoint]
            edge = torch.as_tensor(a[k], device=locus.device)
            relation = 2-edge.long()-2*(locus==endpoint).long()
            result = self.W[:, relation].T
            if self.propagate_ids:
                hi,lo = locus.clamp_min(endpoint), locus.clamp_max(endpoint)
                pid = torch.where(edge,hi*(hi-1)//2+lo+1,0)
                result = result + self.contact_ids(pid)
            return result
        result = legs(first)*legs(second)/(len(ids)**.5)
        if self.incident_only:
            eligible = torch.as_tensor(a[index[first]] | a[index[second]], device=locus.device)
            result = result*eligible[:,None]
        return result

    def pair_states(self, batch):
        return self.pair(torch.cat(self.components(batch), dim=1))

    def trace_scores(self, batch):
        _,n,g,mass = batch[:4]
        h = self.pair_states(batch)
        pooled = h.new_zeros(len(n), h.size(1)).index_add_(0,g,mass[:,None]*h)
        return self.readout(self.norm(pooled)).flatten()

    @torch.no_grad()
    def explain(self, batch):
        """Return bias and signed pair terms, including each target's multiplicity."""
        if self.training:
            raise ValueError("Use evaluation mode for a signed decomposition")
        eff = self.readout.weight.flatten()/(self.norm.running_var+self.norm.eps).sqrt()
        return self.readout.bias[0], batch[3]*((self.pair_states(batch)-self.norm.running_mean)@eff)
