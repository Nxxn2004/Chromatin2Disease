import sys, itertools, json
import numpy as np
sys.path.insert(0,'.')
from chromatin2disease.ensemble import combine
from chromatin2disease.train import evaluate
def suf(s): return '' if s=='s0' else '_'+s
M={'lr':lambda s:f'runs/baseline{suf(s)}:contact','pair':lambda s:f'runs/pair{suf(s)}',
   'hier':lambda s:f'experiments/hierarchy/runs/pnb4_8_{s}','hyb':lambda s:f'experiments/hybrid/runs/resid_sage_x5_{s}',
   'frame':lambda s:f'experiments/geometry/runs/frame2_i3_{s}','aug':lambda s:f'experiments/pretrain/runs/augdrop3_tta8_{s}',
   'interp':lambda s:f'experiments/interpretable/runs/interp_{s}'}
seeds=['s0','s1','s2','s3','s4']
cands=[('lr','hier','pair'),('hier','hyb','frame','aug','pair'),
       ('lr','pair','hier','hyb','frame','aug'),('lr','hier','frame','aug'),
       ('lr','hier','hyb','frame','aug','pair','interp'),('hier','frame','aug'),('hier','frame','aug','pair'),('lr','hier','frame','aug','pair')]
rows=[]
for c in cands:
    r={}
    for s in seeds:
        out=combine([M[k](s) for k in c])
        r[s]={sp:evaluate(*out[sp]) for sp in ('val','test')}
    v=np.mean([r[s]['val']['trace_auc'] for s in seeds[:3]])
    t=[r[s]['test']['trace_auc'] for s in seeds]; b=[r[s]['test']['bag10_auc'] for s in seeds]
    print(f"{'+'.join(c):40s} val012 {v:.4f} test {' '.join(f'{x:.3f}' for x in t)} | mean012 {np.mean(t[:3]):.3f} mean34 {np.mean(t[3:]):.3f} | bag10 {np.mean(b):.3f}", flush=True)
