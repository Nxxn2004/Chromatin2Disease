"""Precompute caches (geo features, contact LR + out-of-fold logits) for the given seeds: python prep.py 1 2 3 4"""
import sys
from common import load, soft_contacts
from hybrid import lr_cached
for s in map(int, sys.argv[1:]):
    data, info = load(s)
    lr_cached(soft_contacts(data, info), data, s)
