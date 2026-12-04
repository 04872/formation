"""Matched, core-pinned comparison of affine conflict split policies.

The holdout is selected using only individual graph reachability and the
conflict of independently shortest paths at their common lower-bound horizon.
Neither a CBS solve nor any result from the compared policies selects cases.
"""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'

import argparse
import csv
import json
import multiprocessing as mp
import statistics
import traceback
from itertools import product
from pathlib import Path
from time import perf_counter

from formation.bary_prune.cbs import CBS
from formation.bary_prune.group_split import GroupSplitCBS
from scripts.diagnostics.audit_bary_prune import check_solution
from scripts.experiments.benchmark_affine_group_split import get_cases
from scripts.experiments.benchmark_affine_window import make_case, physical_cpus

VARIANTS = ('triangle', 'original', 'skip', 'adaptive')
OUT = Path('results/affine_adaptive_split')


def ident(spec):
    return json.dumps(spec, sort_keys=True, separators=(',', ':'))


def prepare_holdout(output, per_stratum=2):
    """Select first eligible seeds in each stratum; save all screening outcomes."""
    manifest = output / 'cases.json'
    if manifest.exists():
        return json.loads(manifest.read_text())
    original = get_cases()
    used = {ident(c) for c in original}
    screening, selected = [], []
    for family, n, density, epsilon in product(('standard', 'extended_circle'), (0, 1), (5, 14), (.05, .30)):
        n = ((4, 5) if family == 'standard' else (6, 8))[n]
        count = 0
        for seed in range(100, 300):
            spec = dict(family=family, n=n, density=density, epsilon=epsilon, seed=seed)
            if ident(spec) in used:
                continue
            row = dict(spec)
            try:
                c = make_case(spec)
                obj = CBS(c, True, perf_counter() + 30.)
                lb = max(int(d[v]) for d, v in zip(obj.reverse, c.start))
                row['lower_bound'] = lb
                row['reachable'] = lb < 1 << 28
                row['independent_conflict'] = False
                if row['reachable']:
                    obj.paths = {}
                    paths = tuple(obj.plan(i, frozenset(), lb) for i in range(c.n))
                    conflict = obj.conflict(paths)
                    row['independent_conflict'] = conflict is not None
                    if conflict is not None:
                        row['conflict_time'] = conflict[0]
                row['selected'] = row['reachable'] and row['independent_conflict']
            except Exception:
                row.update(selected=False, error=traceback.format_exc())
            screening.append(row)
            if row['selected']:
                selected.append(spec)
                count += 1
                if count == per_stratum:
                    break
        if count != per_stratum:
            raise RuntimeError(f'insufficient eligible seeds for {family}, {n}, {density}, {epsilon}')
    result = {'selection': 'first eligible seeds 100..299 per stratum; reachable and independent shortest paths conflict at LB',
              'per_stratum': per_stratum, 'original': original, 'holdout': selected}
    manifest.write_text(json.dumps(result, indent=2) + '\n')
    (output / 'holdout_screening.json').write_text(json.dumps(screening, indent=2) + '\n')
    return result


def key(spec, dataset, repeat, variant):
    return json.dumps([spec, dataset, repeat, variant], sort_keys=True, separators=(',', ':'))


def one(spec, dataset, repeat, variant, cpu, measure):
    timeout = 2. if spec['family'] == 'standard' else 8.
    row = dict(**spec, dataset=dataset, repeat=repeat, variant=variant, cpu=cpu,
               timeout_s=timeout, measure=measure, key=key(spec, dataset, repeat, variant))
    start = perf_counter()
    try:
        case = make_case(spec)
        row['build_s'] = perf_counter() - start
        if variant == 'triangle':
            obj = CBS(case, True, start + timeout)
        else:
            obj = GroupSplitCBS(case, True, start + timeout, policy=variant, measure=measure)
        row['lower_bound'] = int(max(d[v] for d, v in zip(obj.reverse, case.start)))
        status, path, horizon = obj.solve(None)
        row.update(status=status, T=horizon, wall_s=perf_counter()-start,
                   path=path, counters=dict(obj.s), audit=None)
        if path is None:
            row['audit_status'] = 'not_applicable'
        else:
            t = perf_counter()
            try:
                row['audit'] = check_solution(case, path, case.epsilon)
                row['audit_status'] = 'pass'
            except Exception:
                row['audit_status'] = 'fail'
                row['audit_error'] = traceback.format_exc()
            row['audit_s'] = perf_counter() - t
    except Exception:
        row.update(status='error', wall_s=perf_counter()-start, error=traceback.format_exc())
    return row


def worker(cpu, jobs, queue, measure):
    os.sched_setaffinity(0, {cpu})
    try:
        for spec, dataset, repeat, variants in jobs:
            for variant in variants:
                queue.put(one(spec, dataset, repeat, variant, cpu, measure))
    finally:
        queue.put({'_worker_done': cpu})


def successful(row):
    return row['status'] == 'success' and row.get('audit_status') == 'pass'


def summarize(rows, output, variants):
    """Report totals, common-success metrics, and pairwise discordance."""
    grouped = {}
    for row in rows:
        grouped.setdefault((row['dataset'], row['family'], ident({k: row[k] for k in ('family', 'n', 'density', 'epsilon', 'seed')}), row['repeat']), {})[row['variant']] = row
    groups = [('all', 'all'), *[(d, 'all') for d in ('original', 'holdout')],
              *[(d, f) for d in ('original', 'holdout') for f in ('standard', 'extended_circle')]]
    summary, comparisons, distributions = [], [], []
    for dataset, family in groups:
        matching = [(k, v) for k, v in grouped.items() if (dataset == 'all' or k[0] == dataset) and (family == 'all' or k[1] == family)]
        matches = [v for _, v in matching]
        unique_cases = len({(k[0], k[2]) for k, _ in matching})
        complete = [m for m in matches if all(v in m for v in variants)]
        common = [m for m in complete if all(successful(m[v]) for v in variants)]
        for v in variants:
            rr = [m[v] for m in complete]
            cr = [m[v] for m in common]
            row = dict(dataset=dataset, family=family, variant=v, unique_cases=unique_cases, matched_runs=len(rr), common_success=len(cr),
                       success=sum(successful(r) for r in rr), timeout=sum(r['status'] == 'timeout' for r in rr),
                       error=sum(r['status'] == 'error' for r in rr), audit_fail=sum(r.get('audit_status') == 'fail' for r in rr))
            for name in ('wall_s', 'ct_popped', 'ct_expanded', 'ct_generated', 'replan_requests', 'replans'):
                def val(r): return r[name] if name == 'wall_s' else r.get('counters', {}).get(name, 0)
                row[name + '_all_mean'] = statistics.mean(map(val, rr)) if rr else None
                row[name + '_common_mean'] = statistics.mean(map(val, cr)) if cr else None
                row[name + '_common_median'] = statistics.median(map(val, cr)) if cr else None
            summary.append(row)
            for population, pop in (('all', rr), ('common_success', cr)):
                for prefix in ('cert_candidates_', 'cert_nonempty_', 'cert_enqueued_'):
                    for count in range(5):
                        distributions.append(dict(dataset=dataset, family=family, variant=v, population=population,
                                                  measure=prefix[:-1], children=count,
                                                  events=None if v == 'triangle' or (pop and not pop[0].get('measure', True)) else sum(r.get('counters', {}).get(f'{prefix}{count}', 0) for r in pop)))
        for v in variants:
            for base in ('triangle', 'original', 'skip'):
                if v == base or base not in variants or variants.index(base) > variants.index(v):
                    continue
                both = [m for m in complete if successful(m[base]) and successful(m[v])]
                ratios = [m[v]['wall_s'] / m[base]['wall_s'] for m in both if m[base]['wall_s'] > 0]
                comparisons.append(dict(dataset=dataset, family=family, baseline=base, variant=v, unique_cases=unique_cases, matched_runs=len(complete),
                                        both_success=len(both), baseline_only=sum(successful(m[base]) and not successful(m[v]) for m in complete),
                                        variant_only=sum(successful(m[v]) and not successful(m[base]) for m in complete),
                                        neither=sum(not successful(m[v]) and not successful(m[base]) for m in complete),
                                        median_wall_ratio=statistics.median(ratios) if ratios else None,
                                        makespan_mismatch=sum(m[base]['T'] != m[v]['T'] for m in both)))
    for name, records in [('summary.csv', summary), ('paired.csv', comparisons), ('branches.csv', distributions)]:
        with (output / name).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    flat = []
    for r in rows:
        d = {k: v for k, v in r.items() if k not in ('path', 'audit', 'counters', 'error', 'audit_error')}
        d.update({f'counter_{k}': v for k, v in r.get('counters', {}).items()})
        flat.append(d)
    if flat:
        fields = sorted(set().union(*(r.keys() for r in flat)))
        with (output / 'runs.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(flat)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--output', type=Path, default=OUT)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--triangle', action='store_true', help='include triangle point-split baseline')
    p.add_argument('--no-measure', action='store_true', help='disable split distribution instrumentation')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = prepare_holdout(args.output)
    if args.prepare_only:
        print(f"prepared {len(cases['original'])} original and {len(cases['holdout'])} holdout cases")
        return
    variants = VARIANTS if args.triangle else VARIANTS[1:]
    config = {'variants': variants, 'measure': not args.no_measure,
              'timeouts_s': {'standard': 2, 'extended_circle': 8},
              'budget_includes_case_construction': True, 'audited_outside_budget': True}
    config_file = args.output / 'run_config.json'
    if config_file.exists() and json.loads(config_file.read_text()) != json.loads(json.dumps(config)):
        raise ValueError('Existing run configuration differs; use a different output directory')
    config_file.write_text(json.dumps(config, indent=2) + '\n')
    stream = args.output / 'runs.jsonl'
    prior = {}
    if stream.exists():
        for line in stream.read_text().splitlines():
            row = json.loads(line); prior[row['key']] = row
    jobs = []
    for dataset in ('original', 'holdout'):
        for index, spec in enumerate(cases[dataset]):
            for repeat in range(args.repeats):
                offset = (index + repeat) % len(variants)
                order = variants[offset:] + variants[:offset]
                todo = [v for v in order if key(spec, dataset, repeat, v) not in prior]
                if todo: jobs.append((spec, dataset, repeat, todo))
    cpus = physical_cpus()[:args.workers]
    if not cpus: raise RuntimeError('No CPUs available')
    print(f'{len(jobs)} matched groups, {sum(len(j[3]) for j in jobs)} runs, CPUs {cpus}', flush=True)
    ctx = mp.get_context('spawn'); queue = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(cpu, jobs[i::len(cpus)], queue, not args.no_measure)) for i, cpu in enumerate(cpus)]
    for proc in procs: proc.start()
    done = 0
    with stream.open('a', buffering=1) as f:
        while done < len(procs):
            try: row = queue.get(timeout=5)
            except Exception:
                failed = [(proc.pid, proc.exitcode) for proc in procs if proc.exitcode not in (None, 0)]
                if failed: raise RuntimeError(f'Worker failure: {failed}')
                continue
            if '_worker_done' in row: done += 1; continue
            f.write(json.dumps(row, allow_nan=False)+'\n'); prior[row['key']] = row
            print(f"{len(prior)} {row['dataset']} {row['family']} n={row['n']} seed={row['seed']} repeat={row['repeat']} {row['variant']} {row['status']} {row['wall_s']:.3f}s", flush=True)
    for proc in procs: proc.join()
    summarize(list(prior.values()), args.output, variants)
    print(f'finished {len(prior)} rows', flush=True)


if __name__ == '__main__':
    main()
