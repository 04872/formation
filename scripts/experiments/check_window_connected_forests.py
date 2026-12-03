"""Held-out six/eight-car cases: sample only by individual reachability and a root conflict."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from time import perf_counter

from scripts.experiments.benchmark_affine_window import CBS, make_case, one, physical_cpus


def run(job):
    cpu, cases = job
    os.sched_setaffinity(0, {cpu})
    result = []
    variants = ('triangle','layer','window')
    for j, spec in cases:
        for shift in range(3):
            result.append(one(spec,'incremental',variants[(j+shift)%3],8.,cpu))
    return result


def selected(n, density):
    found = []
    for seed in range(20, 300):
        spec = dict(family='extended_circle', n=n, density=density, epsilon=.30, seed=seed)
        case = make_case(spec)
        p = CBS(case, False, perf_counter()+10.)
        T = int(max(d[v] for d,v in zip(p.reverse, case.start)))
        if T >= 1<<28:
            continue
        p.paths = {}
        paths = tuple(p.plan(i,frozenset(),T) for i in range(n))
        if p.conflict(paths) is None:
            continue
        found.append(spec)
        if len(found)==2:
            return found
    raise RuntimeError(f'Insufficient qualifying cases for {n}, {density}')


def main():
    specs = [dict(spec,epsilon=eps) for n in (6,8) for d in (5,14)
             for spec in selected(n,d) for eps in (.30,.60)]
    indexed = list(enumerate(specs))
    cpus = physical_cpus()[:8]
    jobs = [(cpu,indexed[i::len(cpus)]) for i,cpu in enumerate(cpus)]
    output = Path('results/affine_window_cbs/paired/connected_forests.jsonl')
    with ProcessPoolExecutor(len(cpus)) as pool, output.open('w',buffering=1) as f:
        for group in pool.map(run,jobs):
            for row in group:
                f.write(json.dumps(row)+'\n')


if __name__ == '__main__':
    main()
