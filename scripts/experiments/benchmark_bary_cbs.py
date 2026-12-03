"""Paired CBS runs on the existing affine-formation roadmaps."""
import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

from formation.bary_prune.cases import constructed_case, random_case
from formation.bary_prune.cbs import CBS
from scripts.diagnostics.audit_bary_prune import check_solution


def worker(job):
    cpu, cases, timeout, outfile = job
    os.sched_setaffinity(0, {cpu})
    with open(outfile, 'w', buffering=1) as f:
        for index, (family, n, density, seed, eps, rep) in cases:
            for mode, offset in [('incremental', None), ('LB', 0), ('LB+2', 2)]:
                pair = []
                for flip in (0, 1):
                    on = (index + rep + flip) % 2
                    start = perf_counter()
                    c = (constructed_case(n, epsilon=eps) if family == 'constructed' else
                         random_case(seed, density, n, epsilon=eps))
                    planner = CBS(c, on, start+timeout)
                    status, path, T = planner.solve(offset)
                    wall = perf_counter()-start
                    lb = int(max(d[v] for d, v in zip(planner.reverse, c.start)))
                    audit = None if path is None else check_solution(c, path, eps)
                    row = dict(family=family, n=n, density=density, seed=seed, epsilon=eps, repeat=rep,
                               mode=mode, enabled=on, status=status, T=T, lower_bound=lb, wall_s=wall)
                    for field in ('ct_generated','ct_popped','ct_expanded','initial_plans','replan_requests',
                                  'replans','cert_calls','cert_pruned','cert_root','cert_s','horizons'):
                        row[field] = planner.s[field]
                    f.write(json.dumps(dict(**row, path=path, audit=audit))+'\n')
                    pair.append((status,T))
                if all(s in ('success','infeasible','unreachable_single') for s,_ in pair) and pair[0]!=pair[1]:
                    raise RuntimeError((c.name, mode, pair))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--timeout', type=float, default=2.)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seeds', type=int, default=8)
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--forest-instance', nargs=4, metavar=('N','PILLARS','SEED','EPS'),
                   help='repeat one of the forest conditions with a different budget')
    p.add_argument('--output', type=Path, default=Path('results/bary_cbs'))
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    cases = [('constructed', n, 0, 0, .05) for n in (4,5,6,8,10)]
    cases.extend(('forest',n,d,s,e) for n,d,s,e in product((4,5),(5,14),range(args.seeds),(.05,.30)))
    if args.forest_instance:
        n, d, s, eps = args.forest_instance
        cases = [('forest', int(n), int(d), int(s), float(eps))]
    indexed = [(idx, (*case,rep)) for rep in range(args.repeats) for idx,case in enumerate(cases)]
    cpus = sorted(os.sched_getaffinity(0))
    # Use distinct physical cores when Linux exposes their topology.
    cores = {}
    for cpu in cpus:
        topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list')
        key = topology.read_text().strip() if topology.exists() else str(cpu)
        cores.setdefault(key,cpu)
    cpus = list(cores.values())[:args.workers]
    jobs = [(cpu,indexed[i::len(cpus)],args.timeout,args.output/f'worker{i}.jsonl')
            for i,cpu in enumerate(cpus)]
    (args.output/'settings.json').write_text(json.dumps(dict(cpus=cpus, timeout=args.timeout,
        repeats=args.repeats,seeds=args.seeds, order='max arrival, sum arrival, FIFO',
        forest_instance=args.forest_instance, modes=['incremental','LB','LB+2']),indent=2))
    with ProcessPoolExecutor(len(jobs)) as pool:
        list(pool.map(worker,jobs))
    rows = [json.loads(line) for *_,path in jobs for line in path.read_text().splitlines()]
    with (args.output/'runs.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,[k for k in rows[0] if k not in ('path','audit')],extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),'runs')


if __name__ == '__main__':
    main()
