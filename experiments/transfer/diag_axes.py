"""Per-replicate, per-class spread of the deposited coordinates along x, y and z (microscope frame), and of
neighbour steps: checks for an axis-calibration (e.g. z-scale) difference between replicates."""
import numpy as np
import torch

from common import ROOT  # noqa: F401  (sets cwd to the repo root)

meta, starts, xyz = torch.load("cache/chr6_traces.pt", weights_only=False)
ok = (~np.isnan(xyz[..., 0])).sum(1) >= 37
print("rep  label  n   std_x  std_y  std_z (nm, within-trace)   |step| x y z (s=1 neighbours, median)  z/xy")
for (r, l), g in meta[ok].groupby(["replicate", "label"]):
    X = xyz[g.index]
    sd = np.nanmedian(np.nanstd(X, 1), 0)
    st = np.nanmedian(np.abs(np.diff(X, axis=1)), (0, 1))
    print(r, l, len(g), " ".join(f"{v:6.1f}" for v in sd), " | ", " ".join(f"{v:6.1f}" for v in st),
          f" {st[2] / st[:2].mean():.3f}")
