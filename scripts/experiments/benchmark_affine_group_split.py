"""Paired triangle CBS and grouped-split CBS on 80 matched incremental cases."""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'

import argparse
import csv
import json
import multiprocessing as mp
import traceback
from pathlib import Path
from time import perf_counter

from formation.bary_prune.cbs import CBS
from formation.bary_prune.group_split import GroupSplitCBS
from scripts.diagnostics.audit_bary_prune import check_solution
from scripts.experiments.benchmark_affine_window import cases, make_case, physical_cpus

VARIANTS = ('triangle', 'group_split')
SOURCE = Path('results/affine_window_cbs/paired/connected_forests.jsonl')


def get_cases():
    result = cases('standard')
    unique = {}
    for line in SOURCE.read_text().splitlines():
        r = json.loads(line)
        spec = {k: r[k] for k in ('family', 'n', 'density', 'epsilon', 'seed')}
        unique[json.dumps(spec, sort_keys=True)] = spec
    if len(unique) != 16:
        raise ValueError(f'expected 16 unique held-out cases, found {len(unique)}')
    return result + [unique[k] for k in sorted(unique)]


def key(spec, variant):
    return json.dumps([spec, 'incremental', variant], sort_keys=True, separators=(',', ':'))


def one(spec, variant, cpu):
    timeout = 2. if spec['family'] == 'standard' else 8.
    row = dict(**spec, mode='incremental', variant=variant, cpu=cpu, timeout_s=timeout,
               key=key(spec, variant))
    start = perf_counter()
    try:
        case = make_case(spec)
        row['build_s'] = perf_counter() - start
        cls = CBS if variant == 'triangle' else GroupSplitCBS
        obj = cls(case, True, start + timeout)
        lb = int(max(d[v] for d, v in zip(obj.reverse, case.start)))
        status, path, horizon = obj.solve(None)
        row.update(status=status, T=horizon, lower_bound=lb, wall_s=perf_counter()-start,
                   path=path, counters=dict(obj.s), audit=None)
        if path is not None:
            t0 = perf_counter()
            try:
                row['audit'] = check_solution(case, path, case.epsilon)
                row['audit_status'] = 'pass'
            except Exception:
                row['audit_status'] = 'fail'
                row['audit_error'] = traceback.format_exc()
            row['audit_s'] = perf_counter()-t0
        else:
            row['audit_status'] = 'not_applicable'
    except Exception:
        row.update(status='error', wall_s=perf_counter()-start, error=traceback.format_exc())
    return row


def worker(cpu, jobs, out):
    os.sched_setaffinity(0, {cpu})
    try:
        for spec, variants in jobs:
            for variant in variants:
                out.put(one(spec, variant, cpu))
    finally:
        out.put({'_worker_done': cpu})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--output', type=Path, default=Path('results/affine_group_split'))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    stream = args.output/'runs.jsonl'
    prior = {}
    if stream.exists():
        for line in stream.read_text().splitlines():
            row = json.loads(line)
            prior[row['key']] = row
    jobs = []
    for i, spec in enumerate(get_cases()):
        ordered = VARIANTS[i % 2:] + VARIANTS[:i % 2]
        todo = [v for v in ordered if key(spec, v) not in prior]
        if todo:
            jobs.append((spec, todo))
    cpus = physical_cpus()[:args.workers]
    if not cpus:
        raise ValueError('no CPUs selected')
    print(f'{len(jobs)} cases, {sum(len(v) for _, v in jobs)} runs, CPUs {cpus}', flush=True)
    ctx = mp.get_context('spawn')
    queue = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(cpu, jobs[i::len(cpus)], queue))
             for i, cpu in enumerate(cpus)]
    for proc in procs:
        proc.start()
    done = 0
    with stream.open('a', buffering=1) as f:
        while done < len(procs):
            try:
                row = queue.get(timeout=5)
            except Exception:
                failed = [(proc.pid, proc.exitcode) for proc in procs if proc.exitcode not in (None, 0)]
                if failed:
                    raise RuntimeError(f'worker failure: {failed}')
                continue
            if '_worker_done' in row:
                done += 1
            else:
                f.write(json.dumps(row, allow_nan=False)+'\n')
                prior[row['key']] = row
                print(f"{len(prior)} {row['family']} n={row['n']} seed={row['seed']} "
                      f"{row['variant']} {row['status']} {row['wall_s']:.3f}s", flush=True)
    for proc in procs:
        proc.join()
    fields = sorted({k for row in prior.values() for k in row
                     if k not in ('path', 'audit', 'counters', 'error', 'audit_error')})
    with (args.output/'runs.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(prior.values())
    print(f'finished {len(prior)} runs', flush=True)


if __name__ == '__main__':
    main()
