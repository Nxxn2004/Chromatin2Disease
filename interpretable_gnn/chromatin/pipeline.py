"""Shared graph splits, pairing, bags, and metrics used in the report."""
import numpy as np
from sklearn.metrics import roc_auc_score
from .dataset import (read_dataset, split_traces, training_partitions, match_graphs,
                      make_bags, adjacency_for)
from .incident import pack_neighbors

def data(directory):
    y,r,coords=read_dataset(directory)
    train,va,te=split_traces(y,r)
    fit,stop,cal=training_partitions(train,y,r)
    parts=dict(fit=fit,early_stop=stop,calibration=cal,validation=va,test=te)
    assert sum(map(len,parts.values()))==len(set(np.concatenate(list(parts.values()))))==len(y)
    return y,r,coords,parts
def cohort(ix, dataset):
    y,r,c,_=dataset
    p,pr,ids=match_graphs(ix,y,r,c,masks_only=True)
    assert np.all(y[p]==[0,1]) and np.all(r[p]==pr[:,None])
    for i,j in p: np.testing.assert_array_equal(ids[i],ids[j])
    return p,pr,ids
def bagset(group,size,seed=225):
    p,pr,ids=group
    b=make_bags(p,pr,size,seed).reshape(-1,size)
    assert len(np.unique(b))==b.size
    return b
def packed(group,dataset):
    coords=dataset[2]
    return {i:pack_neighbors(ids,adjacency_for(coords,i,ids)) for i,ids in group[2].items()}
def metrics(labels,score,cut):
    pos=score>=cut; hit=pos==labels
    return dict(bags=len(labels),correct=int(hit.sum()),accuracy=float(hit.mean()),auroc=float(roc_auc_score(labels,score)),
                untreated_correct=int(sum(hit&(labels==0))),depleted_correct=int(sum(hit&(labels==1))))
