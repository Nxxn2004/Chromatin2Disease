"""Tests for the FOF-CT reader, visibility matching, graph construction, the models, ensembling and node2vec."""
import itertools
import textwrap

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.loader import DataLoader

from chromatin2disease.compare import paired_bootstrap
from chromatin2disease.ensemble import combine
from chromatin2disease.features import add_geometry, node_features
from chromatin2disease.fofct import read_core_table
from chromatin2disease.graphs import build, read_traces
from chromatin2disease.hiergnn import HierGNN, contact_stats
from chromatin2disease.model import ChromatinGNN, random_rotation
from chromatin2disease.node2vec import locus_graph, random_walks, skipgram, trace_features
from chromatin2disease.pairformer import PairTransformer
from chromatin2disease.train import evaluate, parse_args


def write(tmp_path, name, body):
    p = tmp_path / name
    p.write_text(textwrap.dedent(body).lstrip())
    return p


def test_hafner_style_trailing_commas_quoted_comments_cell_id(tmp_path):
    df = read_core_table(write(tmp_path, "b.csv", """
        ##Table_namespace=4dn_FOF-CT_core,,,,,,,,
        "#Software_Authors: Mateo, LJ; Boettiger, AN",,,,,,,
        628,9,2267.0,2195.4,5449.9,chr6,50590004,50620004,17
        629,9,2270.0,2190.4,5440.9,chr6,50620005,50650005,17
        """))
    assert df.trace_id.tolist() == ["9", "9"] and df.end.iat[1] == 50650005


def synthetic(tmp_path, n_traces=40, n_bins=12, reps=("rep1", "rep2")):
    """Random walks; auxin traces are looser and detect fewer segments, i.e. visibility differs by class."""
    rng, rows = np.random.default_rng(0), []
    for rep in reps:
        for label in (0, 1):
            lines = []
            for t in range(n_traces):
                walk = np.cumsum(rng.normal(scale=100 + 50 * label, size=(n_bins, 3)), axis=0)
                seen = rng.random(n_bins) > 0.1 + 0.2 * label
                lines += [f"{t * n_bins + b},{t},{x:.1f},{y:.1f},{z:.1f},chr6,{30_000 * b},{30_000 * b + 29_999}"
                          for b, (x, y, z) in enumerate(walk) if seen[b] or b == 0]
            path = tmp_path / f"{rep}_{label}.csv"
            path.write_text("\n".join(lines))
            rows.append(dict(path=str(path), label=label, label_name=f"class{label}", replicate=rep, file=path.stem))
    return read_traces(pd.DataFrame(rows))


def test_matching_removes_visibility_and_graphs_are_contacts_only(tmp_path):
    meta, starts, xyz = synthetic(tmp_path)
    data, info = build(meta, starts, xyz, min_loci=6, contact_nm=250.0)
    seen = set()
    for graphs, m in data.values():
        assert len(graphs) == len(m) and (m.groupby("pair").label.agg(sorted) == pd.Series([[0, 1]] * m.pair.nunique(),
                                                                                         index=sorted(m.pair.unique()))).all()
        assert (m.groupby("pair").replicate.nunique() == 1).all()  # partners come from the same replicate
        assert not seen & set(m.trace) and m.trace.is_unique  # each trace used once, in one split only
        seen |= set(m.trace)
        for p, rows in m.groupby("pair"):  # partners have exactly the same segments
            a, b = (graphs[i].bin.tolist() for i in rows.index)
            assert a == b and len(a) >= 6
        for g in graphs:  # contacts only: never between grid neighbours, always in both directions
            e = set(map(tuple, g.edge_index.T.tolist()))
            assert all(abs(g.bin[i] - g.bin[j]) > 1 and (j, i) in e for i, j in e)
        # a classifier on the node sets alone cannot do better than chance
        score = np.array([hash(tuple(g.bin.tolist())) % 1000 for g in graphs], dtype=float)
        assert abs(evaluate(m, score)["trace_auc"] - 0.5) < 1e-9
    assert sum(g.num_edges for g in data["train"][0]) > 0


def test_replicate_split_holds_out_one_replicate(tmp_path):
    meta, starts, xyz = synthetic(tmp_path, reps=("rep1", "rep2", "rep3"))
    data, _ = build(meta, starts, xyz, min_loci=6, contact_nm=250.0, test_replicate="rep3")
    assert set(data["test"][1].replicate) == {"rep3"}
    assert "rep3" not in set(data["train"][1].replicate) | set(data["val"][1].replicate)
    assert set(data["train"][1].replicate) == set(data["val"][1].replicate) == {"rep1", "rep2"}


def test_model_shapes_and_readout(tmp_path):
    meta, starts, xyz = synthetic(tmp_path)
    data, info = build(meta, starts, xyz, min_loci=6, contact_nm=250.0)
    batch = next(iter(DataLoader(data["train"][0], batch_size=8)))
    assert batch.x.shape == (batch.num_nodes, 1) and batch.pos.shape == (batch.num_nodes, 3)  # position, xyz
    configs = [(0, "elu", True, True, "gat"), (1, "none", False, True, "gat"), (6, "elu", True, True, "gat"),
               (3, "elu", True, False, "gat"), (3, "elu", True, True, "sage"), (1, "none", True, False, "sage")]
    for (layers, act, leaky, seg, conv), (norm, residual) in itertools.product(
            configs, [("none", False), ("batch", False), ("batch", True)]):
        model = ChromatinGNN(len(starts), hidden=16, num_layers=layers, act=act, attn_leaky=leaky, segment_info=seg,
                             conv=conv, norm=norm, residual=residual)
        logits, alpha = model(batch, return_attention=True)
        assert logits.shape == (8,)
        assert torch.allclose(torch.zeros(8).index_add_(0, batch.batch, alpha), torch.ones(8), atol=1e-5)
    # the xyz-only model ignores which segment a node is
    model = ChromatinGNN(len(starts), hidden=16, segment_info=False).eval()
    shuffled = batch.clone()
    shuffled.x, shuffled.bin = torch.rand_like(batch.x), torch.randint(0, len(starts), batch.bin.shape)
    assert torch.equal(model(batch), model(shuffled))


def test_node2vec_baseline(tmp_path):
    meta, starts, xyz = synthetic(tmp_path)
    data, info = build(meta, starts, xyz, min_loci=6, contact_nm=250.0)
    n = len(starts)
    W = locus_graph(data["train"][0], n, k=3)
    assert np.allclose(W, W.T) and (np.diag(W) == 0).all() and (W >= 0).all() and (W <= 1).all()
    walks = random_walks(W, walks=2, length=8, p=1.0, q=0.5, rng=np.random.default_rng(0))
    assert all(W[a, b] > 0 for w in walks for a, b in zip(w, w[1:]))  # walks only follow locus-graph edges
    z = skipgram(walks, n, dim=4, window=2, negatives=2, epochs=1, rng=np.random.default_rng(0))
    phi = trace_features(data["test"][0], z)
    assert phi.shape == (len(data["test"][0]), 4) and np.isfinite(phi).all()
    g = data["test"][0][0].clone()
    g.edge_index = g.edge_index[:, :0]
    assert (trace_features([g], z) == 0).all()  # a trace without contacts embeds to zero


def test_random_rotation_preserves_distances():
    pos, batch = torch.randn(20, 3), torch.tensor([0] * 10 + [1] * 10)
    rot = random_rotation(pos, batch, 2)
    for g in (0, 1):
        assert torch.allclose(torch.cdist(pos[batch == g], pos[batch == g]),
                              torch.cdist(rot[batch == g], rot[batch == g]), atol=1e-4)


def test_geometric_features_are_invariant_and_standardised(tmp_path):
    meta, starts, xyz = synthetic(tmp_path)
    data, info = build(meta, starts, xyz, min_loci=6, contact_nm=250.0)
    g = data["test"][0][0]
    q = torch.linalg.qr(torch.randn(3, 3)).Q
    a, names = node_features(g.pos.numpy(), g.bin.numpy(), info["scale"], 250.0)
    b, _ = node_features((g.pos @ q.T).numpy() + 5.0, g.bin.numpy(), info["scale"], 250.0)
    assert a.shape == (g.num_nodes, len(names)) and np.allclose(a, b, atol=1e-6, equal_nan=True)
    n_geo = add_geometry(data, info, 250.0)
    train = torch.cat([g.geo for g in data["train"][0]])
    assert train.shape[1] == n_geo >= len(names) and torch.isfinite(train).all()
    assert torch.allclose(train[:, :len(names)].mean(0), torch.zeros(len(names)), atol=1e-3)  # z-scored on train


def test_geometric_gnns_ignore_orientation(tmp_path):
    meta, starts, xyz = synthetic(tmp_path)
    data, info = build(meta, starts, xyz, min_loci=6, contact_nm=250.0)
    n_geo = add_geometry(data, info, 250.0)
    batch = next(iter(DataLoader(data["train"][0], batch_size=8)))
    rotated = batch.clone()
    rotated.pos = random_rotation(batch.pos, batch.batch, batch.num_graphs)
    for conv, layers in (("sage", 2), ("gat", 2), ("gat", 0)):
        model = ChromatinGNN(len(starts), 16, layers, conv=conv, norm="batch", n_geo=n_geo, seg_readout=True)
        assert model(batch).shape == (8,)
        model.eval()
        assert torch.allclose(model(batch), model(rotated), atol=1e-5)


def test_pair_transformer_scores_each_trace_on_its_own(tmp_path):
    meta, starts, xyz = synthetic(tmp_path)
    data, info = build(meta, starts, xyz, min_loci=6, contact_nm=250.0)
    graphs = data["train"][0][:8]
    for layers in (0, 2):
        model = PairTransformer(len(starts), 16, layers, scale=float(info["scale"]))
        batch = next(iter(DataLoader(graphs, batch_size=8)))
        assert model(batch).shape == (8,)
        model.eval()
        together = model(batch)
        alone = torch.cat([model(next(iter(DataLoader([g], batch_size=1)))) for g in graphs])
        assert torch.allclose(together, alone, atol=1e-5)  # padding and other traces never leak into a score


def test_hier_gnn_scores_each_trace_on_its_own_and_ignores_orientation(tmp_path):
    meta, starts, xyz = synthetic(tmp_path, n_bins=20)
    data, info = build(meta, starts, xyz, min_loci=6, contact_nm=250.0)
    n_geo = add_geometry(data, info, 250.0)
    n, scale = len(starts), float(info["scale"])
    stats = contact_stats(data["train"][0], n, scale)
    model = HierGNN(n, n_geo, scale, stats, hidden=16)
    for p in model.parameters():  # the linear readouts start at zero; make every term count
        p.data += 0.1 * torch.randn_like(p)
    graphs = data["train"][0][:8]
    batch = next(iter(DataLoader(graphs, batch_size=8)))
    assert model(batch).shape == (8,)
    model.eval()
    together = model(batch)
    alone = torch.cat([model(next(iter(DataLoader([g], batch_size=1)))) for g in graphs])
    assert torch.allclose(together, alone, atol=1e-5)  # padding and other traces never leak into a score
    rotated = batch.clone()
    rotated.pos = random_rotation(batch.pos, batch.batch, batch.num_graphs) + 0.5
    assert torch.allclose(together, model(rotated), atol=1e-3)  # blocks are rounded to float16, hence the atol


def test_ensemble_and_paired_bootstrap(tmp_path):
    meta, starts, xyz = synthetic(tmp_path)
    data, _ = build(meta, starts, xyz, min_loci=6, contact_nm=250.0)
    rng = np.random.default_rng(0)
    for run, shift in (("a", 0.0), ("b", 5.0)):
        (tmp_path / run).mkdir()
        for split in ("val", "test"):
            m = data[split][1]
            m.assign(logit=m.label * 2 + rng.normal(size=len(m)) * 3 + shift).to_csv(
                tmp_path / run / f"{split}_predictions.csv", index=False)
    out = combine([str(tmp_path / "a"), str(tmp_path / "b")])
    meta_test, logit = out["test"]
    assert meta_test.label.tolist() == data["test"][1].label.tolist() and "logit" not in meta_test
    assert abs(out["val"][1].mean()) < 1e-9  # members are z-scored on validation logits, so the shift is removed
    d, lo, hi = paired_bootstrap(meta_test, logit, logit, n=50)
    assert d == lo == hi == 0


def test_incompatible_flags_are_rejected():
    for argv in (["--arch", "pair", "--geo"], ["--arch", "pair", "--conv", "sage"], ["--xyz-only", "--geo"],
                 ["--xyz-only", "--seg-readout"], ["--conv", "cf"], ["--arch", "hier", "--geo"],
                 ["--arch", "hier", "--conv", "sage"], ["--arch", "hier", "--seg-readout"], ["--arch", "hier", "--no-rotation"]):
        with pytest.raises(SystemExit):
            parse_args(argv)
    assert parse_args(["--arch", "pair", "--layers", "2"]).arch == "pair"
    hier, gnn = parse_args(["--arch", "hier"]), parse_args([])
    assert (hier.hidden, hier.layers, hier.dropout, hier.batch_size, hier.patience, hier.weight_decay) == (32, 1, 0.3, 64, 10, 1e-2)
    assert (gnn.hidden, gnn.layers, gnn.dropout, gnn.batch_size, gnn.patience, gnn.weight_decay) == (64, 3, 0.2, 10, 12, 1e-4)
    assert parse_args(["--geo", "--conv", "sage", "--seg-readout"]).geo
