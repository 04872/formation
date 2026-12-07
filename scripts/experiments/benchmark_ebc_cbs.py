"""Paired makespan-CBS experiments. Raw records include the certified solution primitives."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
from itertools import product
import json
import os
from pathlib import Path
from time import perf_counter

from formation.bary_prune.ebc_cbs import EBCCBS
from scripts.experiments.benchmark_cbs_space_ablation import physical_cores, verify
from scripts.experiments.benchmark_curve_cbs import (
    BOUNDS, DT, RADIUS, SCENES, SPACING, build_lattice, configuration,
)

# Columns 15:30, rows 9:20 (zero-based) of the authors' random-32-32-20.map.
# Every blocked cell becomes a square with the physical grid spacing as side.
RANDOM_CROP = (
    '..@.@.......@@.', '.......@...@...', '...@.@.@.......', '@..........@...',
    '...@.@.....@...', '........@......', '@.@..@.........', '@....@..@@@....',
    '@..@.@..@@....@', '....@..@......@', '.@.@...@...@...',
)
CASES = {**SCENES, 'random_crop': ([], [
    ((x+.5)*SPACING, (x+1.5)*SPACING, (y+.5)*SPACING, (y+1.5)*SPACING)
    for y, row in enumerate(RANDOM_CROP) for x, ch in enumerate(row) if ch == '@'])}
METHODS = [('baseline', False, False), ('three', True, False),
           ('group', False, True), ('full', True, True)]
METRICS = ('ct_popped','ct_expanded','ct_generated','replans','low_expanded',
           'over_bound_searches','over_bound_expanded','cert_calls','cert_raised',
           'cert_s','cert_geometry_calls','cert_cache_hits','affine_splits','affine_repeated',
           'affine_enlarged_splits','body_set_splits','body_enlarged_splits','last_bound')


def run_block(args):
    out, budget, core, cases = args
    os.sched_setaffinity(0, {core})
    rows = []
    for index, (mode, space, scene, n, epsilon) in cases:
        line = space == 'line'
        template, initial, final = configuration(n, scene)
        methods = METHODS[index % 4:] + METHODS[:index % 4]
        for method, three, grouped in methods:
            t0 = perf_counter()
            lat = build_lattice(BOUNDS, *CASES[scene], SPACING, DT, RADIUS, polyline=line)
            starts = [lat.node(*p, 0) for p in initial]
            goals = [lat.node(*p, 0 if line else 1) for p in final]
            solver = EBCCBS(lat, template, starts, goals, epsilon, RADIUS, t0+budget,
                            polyline=line, three=three, grouped=grouped, affine_mc=mode=='body_affine')
            setup = perf_counter()-t0
            status, paths, T = solver.solve()
            elapsed = perf_counter()-t0
            if paths is not None:
                verify('arc', lat, paths, starts, goals, template, T, epsilon)
            row = dict(mc=mode, space=space, scene=scene, n=n, epsilon=epsilon, method=method,
                       status=status, T=T, elapsed=elapsed, setup_s=setup, budget=budget, core=core,
                       **{k:solver.s[k] for k in METRICS})
            raw = dict(**row, root_bound=getattr(solver, 'root_bound', None), paths=paths,
                       starts=starts, goals=goals, template=template.tolist(), obstacles=CASES[scene],
                       bounds=BOUNDS, dt=DT, spacing=SPACING, radius=RADIUS)
            name = f'{mode}_{space}_{scene}_{n}_{epsilon}_{method}.json'
            (out/'raw'/name).write_text(json.dumps(raw, separators=(',', ':'))+'\n')
            rows.append(row)
            print(mode, space, scene, n, epsilon, method, status, T, round(elapsed,3), flush=True)
    return rows


def record_name(row):
    return '{mc}_{space}_{scene}_{n}_{epsilon}_{method}.json'.format(**row)


def pack_records(out, rows):
    with gzip.open(out/'raw.jsonl.gz','wt',encoding='utf-8') as dest:
        for row in rows:
            dest.write((out/'raw'/record_name(row)).read_text())


def load_record(out, name):
    path = out/'raw'/name
    if path.exists():
        return json.loads(path.read_text())
    with gzip.open(out/'raw.jsonl.gz','rt',encoding='utf-8') as src:
        for line in src:
            row = json.loads(line)
            if record_name(row) == name:
                return row
    raise FileNotFoundError(name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('results/ebc_cbs'))
    p.add_argument('--jobs', type=int, default=12)
    p.add_argument('--confirm', action='store_true', help='repeat three specified matched comparisons')
    p.add_argument('--budget', type=float, default=20.)
    p.add_argument('--scenes', nargs='+', choices=CASES, default=list(CASES))
    p.add_argument('--mc', nargs='+', choices=['body','body_affine'], default=['body','body_affine'])
    p.add_argument('--epsilon', nargs='+', type=float, default=[.23,.10])
    p.add_argument('--robots', nargs='+', type=int, default=[4,6,8])
    p.add_argument('--space', nargs='+', choices=['line','arc'], default=['line','arc'])
    args = p.parse_args()
    (args.out/'raw').mkdir(parents=True, exist_ok=True)
    cores = physical_cores()[:args.jobs]
    if args.confirm:
        selected = [('body','line','staggered',6,.23), ('body','arc','random_crop',4,.10),
                    ('body_affine','line','shear',6,.10)]
        rows = []
        for repeat in range(3):
            dest = args.out/f'repeat{repeat+1}'
            (dest/'raw').mkdir(parents=True, exist_ok=True)
            for row in run_block((dest,args.budget,physical_cores()[-1],
                                  [(j+repeat,s) for j,s in enumerate(selected)])):
                rows.append(dict(repeat=repeat+1, **row))
    else:
        cases = list(enumerate(product(args.mc, args.space, args.scenes, args.robots, args.epsilon)))
        blocks = [(args.out,args.budget,c,cases[j::len(cores)]) for j,c in enumerate(cores)]
        with ProcessPoolExecutor(len(cores)) as pool:
            rows = [r for batch in pool.map(run_block, blocks) for r in batch]
    with (args.out/'runs.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    if not args.confirm:
        pack_records(args.out, rows)


if __name__ == '__main__':
    main()
