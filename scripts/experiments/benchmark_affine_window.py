"""Paired, core-pinned affine CBS benchmark with streaming recoverable results."""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
import csv
import json
import multiprocessing as mp
import traceback
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from formation.bary_prune.cases import random_case
from formation.bary_prune.window_cases import pentagon_case
from formation.bary_prune.cbs import CBS
from formation.bary_prune.affine_window import WindowCBS
from scripts.diagnostics.audit_bary_prune import check_solution

VARIANTS = ('none', 'triangle', 'layer', 'window', 'reject')
FIELDS = ('ct_generated', 'ct_popped', 'ct_expanded', 'initial_plans', 'replan_requests', 'replans',
          'cert_calls', 'cert_pruned', 'cert_root', 'cert_s', 'horizons', 'window_calls',
          'window_prunes', 'window_root_prunes', 'window_unsupported', 'window_seconds',
          'window_solver_errors', 'forced_nodes', 'forced_replan_requests',
          'window_witness_count', 'window_bound_first', 'window_threshold_first',
          'window_gap_first', 'window_gap_max')


def cases(group):
    result = []
    if group in ('all', 'standard'):
        result += [dict(family='standard', n=n, density=d, epsilon=e, seed=s)
                   for n, d, e, s in product((4, 5), (5, 14), (.05, .30), range(8))]
    if group in ('all', 'extended'):
        result += [dict(family='extended_circle', n=n, density=d, epsilon=e, seed=s)
                   for n, d, e, s in product((6, 8), (5, 14), (.05, .30), range(8, 12))]
    if group in ('all', 'constructed'):
        result += [dict(family='pentagon', n=5, copies=m, escape=True, epsilon=.9)
                   for m in (1, 2, 4)]
    return result


def case_key(c, mode, variant):
    return json.dumps([c, mode, variant], sort_keys=True, separators=(',', ':'))


def make_case(spec):
    if spec['family'] == 'pentagon':
        return pentagon_case(spec['copies'], spec['escape'])
    kw = {}
    if spec['family'] == 'extended_circle':
        theta = 2 * np.pi * np.arange(spec['n']) / spec['n']
        kw['template'] = 1.65 * np.column_stack((np.cos(theta), np.sin(theta)))
    return random_case(spec['seed'], spec['density'], spec['n'], epsilon=spec['epsilon'], **kw)


def one(spec, mode, variant, timeout, cpu):
    row = dict(**spec, mode=mode, variant=variant, cpu=cpu, timeout_s=timeout,
               key=case_key(spec, mode, variant))
    start = perf_counter()
    try:
        c = make_case(spec)
        row['build_s'] = perf_counter()-start
        # Include the same map/roadmap construction in each end-to-end budget.
        if variant in ('none', 'triangle'):
            obj = CBS(c, variant == 'triangle', start + timeout)
        else:
            obj = WindowCBS(c, True, start + timeout, window_size=1 if variant == 'layer' else 3)
            obj.propagate = variant != 'reject'
        lb = int(max(d[v] for d, v in zip(obj.reverse, c.start)))
        status, path, horizon = obj.solve({'incremental': None, 'LB': 0, 'LB+2': 2}[mode])
        row.update(status=status, T=horizon, lower_bound=lb, wall_s=perf_counter()-start,
                   path=path, audit=None, counters=dict(obj.s))
        for field in FIELDS:
            row[field] = obj.s[field]
        if path is not None:
            audit_start = perf_counter()
            try:
                row['audit'] = check_solution(c, path, c.epsilon)
                row['audit_status'] = 'pass'
            except Exception:
                row['audit_status'] = 'fail'
                row['audit_error'] = traceback.format_exc()
            row['audit_s'] = perf_counter() - audit_start
        else:
            row['audit_status'] = 'not_applicable'
    except Exception:
        row.update(status='error', wall_s=perf_counter()-start, error=traceback.format_exc())
    return row


def worker(cpu, jobs, out, timeout):
    os.sched_setaffinity(0, {cpu})
    try:
        for spec, plan in jobs:
            for mode, variant in plan:
                out.put(one(spec, mode, variant, timeout, cpu))
    finally:
        out.put({'_worker_done': cpu})


def physical_cpus():
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        p = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list')
        cores.setdefault(p.read_text().strip() if p.exists() else str(cpu), cpu)
    return list(cores.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--timeout', type=float, default=2.)
    p.add_argument('--workers', type=int, default=10)
    p.add_argument('--phase', choices=('all', 'baseline', 'window'), default='all')
    p.add_argument('--group', choices=('all', 'standard', 'extended', 'constructed'), default='all')
    p.add_argument('--output', type=Path, default=Path('results/affine_window_cbs'))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    stream = args.output / 'runs.jsonl'
    prior = {}
    if stream.exists():
        for line in stream.read_text().splitlines():
            try:
                r = json.loads(line)
                if 'key' in r: prior[r['key']] = r
            except json.JSONDecodeError:
                raise RuntimeError('Truncated results line; repair before resuming')
    variants = VARIANTS if args.phase == 'all' else (VARIANTS[:2] if args.phase == 'baseline' else VARIANTS[2:])
    grouped = []
    for index, spec in enumerate(cases(args.group)):
        modes = ('LB', 'incremental') if spec['family'] == 'pentagon' else ('incremental', 'LB+2')
        plan = []
        for mi, mode in enumerate(modes):
            rotated = VARIANTS[(index+mi) % 5:] + VARIANTS[:(index+mi) % 5]
            plan += [(mode, v) for v in rotated if v in variants and case_key(spec, mode, v) not in prior]
        if plan: grouped.append((spec, plan))
    cpus = physical_cpus()[:args.workers]
    if not cpus: raise RuntimeError('No CPUs available')
    print(f'launch {len(grouped)} cases, {sum(len(p) for _,p in grouped)} runs, CPUs {cpus}', flush=True)
    ctx = mp.get_context('spawn')
    queue = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(cpu, grouped[i::len(cpus)], queue, args.timeout))
             for i, cpu in enumerate(cpus)]
    for proc in procs: proc.start()
    done = 0
    with stream.open('a', buffering=1) as f:
        while done < len(procs):
            try:
                row = queue.get(timeout=5)
            except Exception:
                failed = [(p.pid, p.exitcode) for p in procs if p.exitcode not in (None, 0)]
                if failed: raise RuntimeError(f'Worker failure: {failed}')
                continue
            if '_worker_done' in row:
                done += 1
            else:
                f.write(json.dumps(row, allow_nan=False)+'\n')
                prior[row['key']] = row
                print(f"{len(prior)} {row['family']} {row['mode']} {row['variant']} {row['status']} {row['wall_s']:.3f}s", flush=True)
    for proc in procs: proc.join()
    fields = sorted({k for row in prior.values() for k in row if k not in ('path', 'audit', 'counters', 'error', 'audit_error')})
    with (args.output/'runs.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fields, extrasaction='ignore'); w.writeheader(); w.writerows(prior.values())
    print(f'finished: {len(prior)} unique rows', flush=True)


if __name__ == '__main__': main()
