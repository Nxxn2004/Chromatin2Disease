"""Reproduce the detection-only control and the two tables in Kota's sections."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .attribution import pair_scores
from .dataset import adjacency_for
from .io import LOCUS_COUNT
from .pipeline import bagset, cohort, metrics
from .scoring import calibration_cutoff, graph_logits
from .training import select_cutoff


def missingness(dataset):
    """Fit detection-frequency classifiers before and after taking shared segments."""
    labels, _, coordinates, parts = dataset
    names = ('fit', 'early_stop', 'calibration', 'validation')
    matched = {name: cohort(parts[name], dataset) for name in names}
    bags = {
        'fit': np.vstack([bagset(matched['fit'], 10, seed) for seed in range(110001, 110013)]),
        'early_stop': bagset(matched['early_stop'], 10),
        'calibration': bagset(matched['calibration'], 10, 224),
        'validation': bagset(matched['validation'], 50),
    }
    target = {s: labels[b[:, 0]] for s, b in bags.items()}
    output = {}
    for shared_only in (False, True):
        features = {}
        for s in names:
            observed = np.zeros((len(labels), LOCUS_COUNT), dtype=np.uint8)
            for idx, shared in matched[s][2].items():
                ids = shared if shared_only else coordinates[idx][0]
                observed[idx, ids] = 1
            features[s] = observed[bags[s]].mean(axis=1)
        if shared_only:
            np.testing.assert_array_equal(features['validation'][::2], features['validation'][1::2])
        best_auc = -1
        with threadpool_limits(limits=2):
            for c in (.01, .1, 1., 10., 100.):
                classifier = LogisticRegression(C=c, solver='lbfgs', max_iter=1000, tol=1e-8)
                classifier.fit(features['fit'], target['fit'],
                               sample_weight=np.full(len(target['fit']), 1 / 12))
                auc = roc_auc_score(target['early_stop'], classifier.decision_function(features['early_stop']))
                if auc > best_auc:
                    best_auc, best_model = auc, classifier
        cutoff = select_cutoff(target['calibration'], best_model.decision_function(features['calibration']))
        logits = best_model.decision_function(features['validation'])
        output['after_matching' if shared_only else 'before_cropping'] = metrics(target['validation'], logits, cutoff)
    return output


def paired_intervals(scores, labels, runs, cutoff):
    """Percentile intervals: jointly resample counterpart bags within each run."""
    s = scores.reshape(-1, 2)
    assert np.all(labels.reshape(-1, 2) == [0, 1])
    groups = [np.flatnonzero(runs == run) for run in np.unique(runs)]
    rng = np.random.default_rng(224)
    draws = np.concatenate([rng.choice(ids, (20000, len(ids)), replace=True) for ids in groups], axis=1)
    summary = []
    for ix in np.array_split(draws, 100):
        neg, pos = s[ix, 0], s[ix, 1]
        accuracy = ((neg < cutoff).sum(1) + (pos >= cutoff).sum(1)) / (2 * s.shape[0])
        diff = pos[:, :, None] - neg[:, None, :]
        auc = ((diff > 0) + .5 * (diff == 0)).mean(axis=(1, 2))
        summary.append(np.column_stack([accuracy, auc]))
    low, high = np.quantile(np.concatenate(summary), [.025, .975], axis=0)
    return {'accuracy_interval': [low[0], high[0]], 'auroc_interval': [low[1], high[1]]}


def table_one(dataset, model):
    labels, runs, _, parts = dataset
    cutoff = calibration_cutoff(model, dataset)
    test = cohort(parts['test'], dataset)
    logits = graph_logits(model, test, dataset)
    result = {'cutoff_logit': cutoff, 'test': {}}
    for size in (10, 50):
        bags = bagset(test, size)
        truth = labels[bags[:, 0]]
        score = logits[bags].mean(axis=1)
        pair_runs = runs[bags[::2, 0]]
        assert np.all(runs[bags[::2]] == pair_runs[:, None]) and np.all(runs[bags[1::2]] == pair_runs[:, None])
        result['test'][size] = {**metrics(truth, score, cutoff), **paired_intervals(score, truth, pair_runs, cutoff)}
    return result


def contact_statistics(dataset, model, subsets, *, fixed_test=False):
    """Sum signed contributions on observed edges, and count observable contact opportunities."""
    labels, _, coords, parts = dataset
    dims = (2, LOCUS_COUNT, LOCUS_COUNT)
    contributions = np.zeros(dims)
    hits, visible = np.zeros(dims, dtype=int), np.zeros(dims, dtype=int)
    totals = np.zeros(2, dtype=int)
    for name in subsets:
        matched = cohort(parts[name], dataset)
        indices = bagset(matched, 50).ravel() if fixed_test else matched[0].ravel()
        split_contributions = np.zeros(dims)
        for start in range(0, len(indices), 32):
            batch = indices[start:start + 32]
            graphs = [(matched[2][idx], adjacency_for(coords, idx, matched[2][idx])) for idx in batch]
            for idx, (ids, adj), (_, terms) in zip(batch, graphs, pair_scores(model, graphs)):
                y = labels[idx]
                totals[y] += 1
                visible[y][np.ix_(ids, ids)] += 1
                i, j = np.where(np.triu(adj, 1))
                hits[y, ids[i], ids[j]] += 1
                split_contributions[y, ids[i], ids[j]] += terms[i, j] + terms[j, i]
        contributions += split_contributions
    i, j = np.triu_indices(LOCUS_COUNT, 2)
    gaps = (contributions[1] / totals[1] - contributions[0] / totals[0])[i, j]
    order = np.argsort(-np.abs(gaps), kind='stable')
    ranks = {(int(i[t]), int(j[t])): n for n, t in enumerate(order, 1)}
    return ranks, hits, visible


def table_two(dataset, model):
    dev, _, _ = contact_statistics(dataset, model, ('fit', 'early_stop', 'calibration', 'validation'))
    top_five = list(dev)[:5]
    test, hits, visible = contact_statistics(dataset, model, ('test',), fixed_test=True)
    rows = []
    for i, j in top_five:
        row = dict(edge=f'{i+4}-{j+4}', development_rank=dev[i,j], test_rank=test[i,j])
        for y, name in enumerate(('untreated', 'depleted')):
            row[name] = {'edges': int(hits[y,i,j]), 'both_visible': int(visible[y,i,j])}
        rows.append(row)
    return rows
