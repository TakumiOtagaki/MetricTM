"""Print first-stage pair decisions for one fixed-correspondence coordinate pool."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from .api import PairResult, screen, screen_files


def demo():
    # Four labeled sites; uniform expansion changes every internal distance.
    base = np.array([[1,1,1], [1,-1,-1], [-1,1,-1], [-1,-1,1]], dtype=float)
    return np.stack([base, base + 4, 1.32*base, 4*base])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='*', type=Path, help='one pool NPZ or two or more PDB/mmCIF files')
    parser.add_argument('--chain', help='RNA chain ID for structure files')
    parser.add_argument('--d', type=float, help='common distance scale in Angstrom (demo: 1)')
    parser.add_argument('--tau', default=.8, type=float)
    args = parser.parse_args()
    try:
        if args.files and args.d is None:
            parser.error('supply --d for your pool')
        if args.chain and not args.files:
            parser.error('--chain requires structure files')
        if args.files:
            results = screen_files(args.files, d=args.d, tau=args.tau, chain=args.chain)
        else:
            results = screen(demo(), 1 if args.d is None else args.d, args.tau)
        first = next(results)
        writer = csv.writer(sys.stdout, lineterminator='\n')
        writer.writerow(PairResult._fields)
        writer.writerow(first)
        writer.writerows(results)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
