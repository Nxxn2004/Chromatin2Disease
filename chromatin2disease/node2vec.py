"""node2vec baseline (Grover & Leskovec 2016): segment embeddings from the locus contact graph, pooled per trace.

1. Locus graph, from training traces only and without labels. Nodes are the 73 chr6 segments. Edge (i, j) is
   weighted by how often i and j are in contact, over the training traces that contain both. Each segment keeps
   its ``k`` strongest partners (symmetrised), so that node2vec's return (p) and in-out (q) parameters have a
   neighbourhood to act on; the full contact-frequency graph is nearly complete.
2. node2vec. Biased second-order random walks on the weighted locus graph, then a skip-gram with negative
   sampling, give one ``dim``-dimensional embedding z_s per segment.
3. Trace embedding. node2vec's Hadamard edge operator, summed over the trace's contacts and divided by its node
   count: phi(G) = (1/|V|) sum_{(i,j) in E} z_i * z_j. A logistic regression classifies phi(G).

Each trace graph is not embedded separately: node2vec embeddings are only defined up to rotation within one graph,
so per-trace embeddings would not be comparable across traces. The shared locus graph keeps them comparable.

    python -m chromatin2disease.node2vec --out runs/node2vec

Writes config.json, metrics.json, val/test_predictions.csv and the segment embeddings (embeddings.npy).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .graphs import SPLITS, load_dataset
from .train import evaluate, fmt


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test-replicate", default=None, choices=["rep1", "rep2", "rep3"], help="hold out this replicate as test")
    p.add_argument("--min-loci", type=int, default=37)
    p.add_argument("--contact-nm", type=float, default=238.0)
    p.add_argument("--k", type=int, default=10, help="strongest contact partners kept per segment in the locus graph")
    p.add_argument("--dim", type=int, default=64, help="embedding size")
    p.add_argument("--walks", type=int, default=200, help="walks per segment")
    p.add_argument("--walk-length", type=int, default=40)
    p.add_argument("--window", type=int, default=5, help="skip-gram context size on each side")
    p.add_argument("--p", type=float, default=1.0, help="return parameter")
    p.add_argument("--q", type=float, default=1.0, help="in-out parameter")
    p.add_argument("--negatives", type=int, default=5)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--C", type=float, default=0.05, help="inverse L2 strength of the logistic regression")
    p.add_argument("--seed", type=int, default=0, help="split, walk and embedding seed")
    p.add_argument("--out", default=None, help="run directory (default runs/node2vec_<time>)")
    return p.parse_args(argv)


def locus_graph(graphs, n, k):
    """Contact frequency per segment pair over ``graphs``, sparsified to each segment's ``k`` strongest partners."""
    both, contact = np.zeros((n, n)), np.zeros((n, n))
    for g in graphs:
        b = g.bin.numpy()
        both[np.ix_(b, b)] += 1
        np.add.at(contact, (b[g.edge_index[0].numpy()], b[g.edge_index[1].numpy()]), 1)
    w = np.divide(contact, both, out=np.zeros_like(contact), where=both > 0)
    keep = np.zeros((n, n), bool)
    keep[np.arange(n)[:, None], np.argsort(-w, axis=1)[:, :k]] = True
    return np.where((keep | keep.T) & (w > 0), w, 0.0)


def random_walks(W, walks, length, p, q, rng):
    """node2vec walks: from t -> v, step to x with probability ~ W[v, x] / p if x = t, W[v, x] if x ~ t, else W[v, x] / q."""
    n, adj, out = len(W), W > 0, []
    for _ in range(walks):
        for start in rng.permutation(n):
            walk = [start]
            while len(walk) < length and W[walk[-1]].any():
                v = walk[-1]
                prob = W[v].copy()
                if len(walk) > 1:
                    t = walk[-2]
                    prob *= np.where(adj[t], 1.0, 1 / q)
                    prob[t] = W[v, t] / p
                walk.append(rng.choice(n, p=prob / prob.sum()))
            out.append(walk)
    return out


def skipgram(walks, n, dim, window, negatives, epochs, rng, batch=4096):
    """Skip-gram with negative sampling (unigram^0.75 noise). Returns the (n, dim) input embeddings."""
    pairs = np.array([(w[i], w[j]) for w in walks for i in range(len(w))
                      for j in range(max(0, i - window), min(len(w), i + window + 1)) if j != i])
    noise = torch.tensor(np.bincount(np.concatenate(walks), minlength=n) ** 0.75, dtype=torch.float)
    emb, ctx = torch.nn.Embedding(n, dim), torch.nn.Embedding(n, dim)
    torch.nn.init.normal_(emb.weight, std=0.1)
    torch.nn.init.zeros_(ctx.weight)
    opt = torch.optim.Adam([emb.weight, ctx.weight], lr=0.01)
    for _ in range(epochs):
        pairs = pairs[rng.permutation(len(pairs))]
        for s in range(0, len(pairs), batch):
            u, v = torch.tensor(pairs[s:s + batch]).T
            neg = torch.multinomial(noise, len(u) * negatives, replacement=True).view(len(u), negatives)
            eu = emb(u)
            loss = -(F.logsigmoid((eu * ctx(v)).sum(-1)) + F.logsigmoid(-(eu[:, None] * ctx(neg)).sum(-1)).sum(-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return emb.weight.detach().numpy()


def trace_features(graphs, z):
    """phi(G) = (1/|V|) sum over directed contact edges of z_i * z_j (each contact counted in both directions)."""
    out = np.zeros((len(graphs), z.shape[1]))
    for k, g in enumerate(graphs):
        b, (s, t) = g.bin.numpy(), g.edge_index.numpy()
        out[k] = (z[b[s]] * z[b[t]]).sum(0) / len(b)
    return out


def main(argv=None):
    args = parse_args(argv)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    data, info = load_dataset(args.seed, args.min_loci, args.contact_nm, args.test_replicate)
    n = len(info["starts"])
    W = locus_graph(data["train"][0], n, args.k)
    walks = random_walks(W, args.walks, args.walk_length, args.p, args.q, rng)
    z = skipgram(walks, n, args.dim, args.window, args.negatives, args.epochs, rng)
    print(f"locus graph: {int((W > 0).sum() / 2)} edges; {len(walks)} walks; embeddings {z.shape}")

    X = {k: trace_features(data[k][0], z) for k in SPLITS}
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=args.C, max_iter=3000))
    clf.fit(X["train"], data["train"][1].label)
    out = Path(args.out or f"runs/node2vec_{time.strftime('%Y%m%d-%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for k in SPLITS:
        logit = clf.decision_function(X[k])
        metrics[k] = evaluate(data[k][1], logit)
        print(f"{k:5s} {fmt(metrics[k])}")
        if k != "train":
            data[k][1].assign(logit=logit).to_csv(out / f"{k}_predictions.csv", index=False)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    np.save(out / "embeddings.npy", z)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
