"""Print first-stage pair decisions for one fixed-correspondence coordinate pool."""
import argparse
import csv
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

from centers import center_pair_bounds
from structure_input import read_pool
from metrictm import fit, matching_upper, score


def index(coords, seed=20261206):
    rng = np.random.default_rng(seed)
    length = coords.shape[1]
    reference = coords[rng.integers(len(coords))]
    poses = np.stack([fit(model, reference) for model in coords])
    edges = np.stack([rng.permutation(length)[:2*(length//2)].reshape(-1, 2)
                      for _ in range(8)])
    lengths = np.linalg.norm(coords[:, edges[:, :, 0]] - coords[:, edges[:, :, 1]], axis=-1)
    return poses, lengths


def demo():
    # Four labeled sites; uniform expansion changes every internal distance.
    base = np.array([[1,1,1], [1,-1,-1], [-1,1,-1], [-1,-1,1]], dtype=float)
    return np.stack([base, base + 4, 1.32*base, 4*base])


def screen(coords, d, tau):
    if (coords.ndim != 3 or coords.shape[-1] != 3 or min(coords.shape[:2]) < 2
            or not np.isfinite(coords).all() or not np.isfinite(d) or d <= 0
            or not 0 <= tau <= 1):
        raise ValueError('need finite (N,L,3) coordinates, N,L >= 2, d > 0 and 0 <= tau <= 1')
    poses, features = index(coords)
    # Use model 0 as the predeclared representative. Each spoke gets one fit.
    spokes = {(0,j): score(fit(coords[j], coords[0]), coords[0], d)
              for j in range(1,len(coords))}
    inferred = center_pair_bounds(spokes, tau)
    for i,j in combinations(range(len(coords)), 2):
        if (i,j) in inferred:
            lower, center = inferred[i,j]
            yield i,j,'accept',f'center_{center}',lower,1.0
            continue
        lower = score(poses[i], poses[j], d)
        reason = 'common_pose'
        if (i,j) in spokes and spokes[i,j] > lower:
            lower, reason = spokes[i,j], 'spoke_pose'
        upper = matching_upper(features[i], features[j], coords.shape[1], d)
        if lower >= tau:
            state = 'accept'
        elif upper < tau:
            state, reason = 'reject', 'two_site_upper'
        else:
            state, reason = 'unresolved', 'interval_contains_cutoff'
        yield i,j,state,reason,lower,upper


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
        coords = read_pool(args.files, args.chain) if args.files else demo()
        if args.chain and not args.files:
            parser.error('--chain requires structure files')
        if (coords.ndim != 3 or coords.shape[-1] != 3 or min(coords.shape[:2]) < 2
                or not np.isfinite(coords).all()):
            raise ValueError('expected finite coordinates shaped (N,L,3) with N,L >= 2')
        if not 0 <= args.tau <= 1 or (args.d is not None and
                                       (not np.isfinite(args.d) or args.d <= 0)):
            raise ValueError('require 0 <= tau <= 1 and a positive finite d')
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['i','j','decision','reason','lower','upper'])
    for i,j,state,reason,lo,hi in screen(coords, 1 if args.d is None else args.d, args.tau):
        writer.writerow([i,j,state,reason,lo,hi])


if __name__ == '__main__':
    main()
