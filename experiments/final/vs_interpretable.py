"""Final model (5-GNN ensemble) and best single GNN vs the faithful re-implementation of the interpretable model, same matched splits."""
import sys, json
import numpy as np
sys.path.insert(0, '.')
from chromatin2disease.ensemble import combine, load_logits
from chromatin2disease.train import evaluate
from chromatin2disease.compare import paired_bootstrap
def suf(s): return '' if s == 's0' else '_' + s
MEM = {'hier': 'experiments/hierarchy/runs/pnb4_8_{s}', 'hyb': 'experiments/hybrid/runs/resid_sage_x5_{s}',
       'frame': 'experiments/geometry/runs/frame2_i3_{s}', 'aug': 'experiments/pretrain/runs/augdrop3_tta8_{s}', 'pair': 'runs/pair{x}'}
def ens5(s): return combine([v.format(s=s, x=suf(s)) for v in MEM.values()])['test']
def single(path): m, l = load_logits(path, 'test'); return m, l
rows = []
for s in ['s0', 's1', 's2', 's3', 's4', 'rep1', 'rep2', 'rep3']:
    interp_m, interp = single(f'experiments/interpretable/runs/interp_{s}')
    ms = evaluate(interp_m, interp)
    cands = {'hier': single(MEM['hier'].format(s=s))}
    if s not in ('rep1', 'rep2'):
        cands['ens5'] = ens5(s)
    for name, (m, l) in cands.items():
        assert (m[['trace', 'label']].values == interp_m[['trace', 'label']].values).all()
        e = evaluate(m, l); d, lo, hi = paired_bootstrap(m, l, interp)
        rows.append(dict(split=s, model=name, trace=e['trace_auc'], bag10=e['bag10_auc'], bag50=e['bag50_auc'],
                         interp_trace=ms['trace_auc'], interp_bag10=ms['bag10_auc'], interp_bag50=ms['bag50_auc'], d=d, lo=lo, hi=hi))
        r = rows[-1]
        print(f"{s:5s} {name:5s} trace {r['trace']:.3f} vs interp {r['interp_trace']:.3f}  d {d:+.3f} ({lo:+.3f},{hi:+.3f}) | bag10 {r['bag10']:.3f} vs {r['interp_bag10']:.3f} | bag50 {r['bag50']:.3f} vs {r['interp_bag50']:.3f}", flush=True)
json.dump(rows, open('experiments/final/vs_interpretable.json', 'w'), indent=1)
