"""Reproduce Kota's preliminary analysis, pairwise model, and results."""
import argparse
import json
from pathlib import Path

import torch

from chromatin.pipeline import data
from chromatin.report_results import missingness, table_one, table_two
from chromatin.scoring import train_one, load_one

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['train', 'missingness', 'table1', 'table2'])
    parser.add_argument('--data', type=Path, default=ROOT.parent / 'data')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'output/seed11.pt')
    args = parser.parse_args()
    if args.task in ('table1', 'table2') and not args.checkpoint.is_file():
        parser.error("First run 'python run.py train' or supply --checkpoint.")
    torch.set_num_threads(2)
    ds = data(args.data)
    if args.task == 'train':
        train_one(ds, args.checkpoint)
        print(f'Saved {args.checkpoint}')
        return
    if args.task == 'missingness':
        result = missingness(ds)
    else:
        model = load_one(args.checkpoint)
        result = (table_one if args.task == 'table1' else table_two)(ds, model)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
