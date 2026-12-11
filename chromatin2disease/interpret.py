"""Average virtual-node attention per chr6 segment and class on the test set, to find the segments the model relies
on (proposal: "use the attention scores to prioritise the nodes"). Attention is multiplied by graph size, so 1 means
"average node". Writes attention_chr6.csv and .png into the run directory.

    python -m chromatin2disease.interpret runs/<run>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from .train import build_model, parse_args, prepare


def main(run):
    run = Path(run)
    args = parse_args([])
    vars(args).update(json.loads((run / "config.json").read_text()))
    if args.arch != "gnn":
        sys.exit("interpret.py needs a GNN run: the pair transformer has no virtual-node attention")
    data, info = prepare(args)
    graphs, meta = data["test"]
    model = build_model(info, args)
    model.load_state_dict(torch.load(run / "best.pt"))
    model.eval()

    rows = []
    with torch.no_grad():
        for b in DataLoader(graphs, batch_size=256):
            g = b.batch.numpy()
            alpha = model(b, return_attention=True)[1].numpy()
            rows.append(pd.DataFrame({"start": info["starts"][b.bin.numpy()], "label": b.y.numpy()[g].astype(int),
                                      "attention": alpha * np.bincount(g)[g]}))
    names = meta.groupby("label").label_name.first()
    tab = pd.concat(rows).pivot_table(index="start", columns="label", values="attention").rename(columns=names)
    tab.to_csv(run / "attention_chr6.csv")
    ax = tab.set_index(tab.index / 1e6).plot(figsize=(10, 3), title="chr6: readout attention per segment")
    ax.set(xlabel="genomic position (Mb)", ylabel="attention x graph size")
    ax.figure.tight_layout()
    ax.figure.savefig(run / "attention_chr6.png", dpi=150)
    print(f"wrote attention table and plot to {run}")


if __name__ == "__main__":
    main(sys.argv[1])
