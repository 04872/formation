"""Paired skip versus post-construction remaining-margin certificate experiment."""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'

import argparse
from contextlib import contextmanager
from fractions import Fraction
import json
import math
import multiprocessing as mp
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np
import formation.bary_prune.group_split as group_split
from formation.bary_prune.group_split import GroupSplitCBS
from scripts.diagnostics.audit_bary_prune import check_solution
from scripts.experiments.benchmark_affine_adaptive_split import key, prepare_holdout, summarize
from scripts.experiments.benchmark_affine_window import make_case, physical_cpus

VARIANTS = ('skip', 'remaining_margin')
OUT = Path('results/affine_remaining_margin')


@contextmanager
def post_construction_margin(stats):
    original_function = group_split._make_bans
    def make_bans(agents, vertices, scores, current, threshold, k, policy, clock,
                  original=None, lower_scores=None):
        assert policy == 'skip'
        full = original_function(agents, vertices, scores, current, threshold, k,
                                 'original', clock, lower_scores=lower_scores)
        live = [j for j, (entry, ids) in enumerate(zip(full, vertices))
                if len(entry[1]) < len(ids)]
        baseline = [full[j] for j in live]
        # Derive the box floor from the actual banned vertices, including ties.
        floors = np.array([float(min(val for v, val in zip(ids, vals)
                                    if (k, -1, int(v)) in entry[1]))
                           for entry, ids, vals in zip(full, vertices, scores)])
        layer_minima = [float(vals.min()) for vals in scores]
        removed = set()
        stats['margin_checks'] += 1
        for j in sorted(live, key=lambda j: float(floors[j] - layer_minima[j])):
            clock()
            candidate = float(floors.sum() - floors[j] + layer_minima[j])
            stats['margin_candidate_checks'] += 1
            # Audit close comparisons against exact arithmetic on the input floats.
            tolerance = 8 * math.ulp(max(abs(candidate), abs(threshold), 1.0))
            if abs(candidate - threshold) <= tolerance:
                exact = sum((Fraction.from_float(float(v)) for v in floors), Fraction())
                exact += Fraction.from_float(layer_minima[j]) - Fraction.from_float(float(floors[j]))
                exact -= Fraction.from_float(float(threshold))
                stats['margin_near_boundary'] += 1
                stats['margin_rounding_disagreement'] += int((candidate > threshold) != (exact > 0))
                stats['margin_exact_equality'] += int(exact == 0)
            if candidate > threshold:
                floors[j] = layer_minima[j]
                removed.add(j)
            else:
                break
        stats['margin_changed'] += int(bool(removed))
        stats['margin_saved_children'] += len(removed)
        if not removed:
            return baseline
        return [entry for j, entry in enumerate(full) if j in live and j not in removed]
    group_split._make_bans = make_bans
    try:
        yield
    finally:
        group_split._make_bans = original_function


def one(spec, dataset, repeat, variant, cpu):
    timeout = 2. if spec['family'] == 'standard' else 8.
    row = dict(**spec, dataset=dataset, repeat=repeat, variant=variant, cpu=cpu,
               timeout_s=timeout, measure=True, key=key(spec, dataset, repeat, variant))
    start = perf_counter()
    try:
        case = make_case(spec)
        row['build_s'] = perf_counter() - start
        obj = GroupSplitCBS(case, True, start + timeout, policy='skip', measure=True)
        row['lower_bound'] = int(max(d[v] for d, v in zip(obj.reverse, case.start)))
        if variant == 'remaining_margin':
            with post_construction_margin(obj.s):
                status, path, horizon = obj.solve(None)
        else:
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


def worker(cpu, jobs, queue):
    os.sched_setaffinity(0, {cpu})
    try:
        for spec, dataset, repeat, variants in jobs:
            for variant in variants:
                queue.put(one(spec, dataset, repeat, variant, cpu))
    finally:
        queue.put({'_worker_done': cpu})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--output', type=Path, default=OUT)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    # Reuse the already screened, independent 112-condition manifest.
    source = Path('results/affine_adaptive_split/cases.json')
    cases = json.loads(source.read_text())
    (args.output / 'cases.json').write_text(json.dumps(cases, indent=2)+'\n')
    config = {'variants': VARIANTS, 'measure': True,
              'timeouts_s': {'standard': 2, 'extended_circle': 8},
              'budget_includes_case_construction': True, 'audited_outside_budget': True,
              'manifest': str(source), 'rotation': 'case index + repeat, same CPU per pair',
              'boundary_audit': 'within 8 ulp of threshold, compare exact rational arithmetic of input floats'}
    config_file = args.output / 'run_config.json'
    if config_file.exists() and json.loads(config_file.read_text()) != json.loads(json.dumps(config)):
        raise ValueError('Existing run configuration differs; use a different output directory')
    config_file.write_text(json.dumps(config, indent=2)+'\n')
    stream = args.output / 'runs.jsonl'
    prior = {}
    if stream.exists():
        for line in stream.read_text().splitlines():
            row = json.loads(line); prior[row['key']] = row
    jobs = []
    for dataset in ('original', 'holdout'):
        for index, spec in enumerate(cases[dataset]):
            for repeat in range(args.repeats):
                offset = (index + repeat) % len(VARIANTS)
                order = VARIANTS[offset:] + VARIANTS[:offset]
                todo = [v for v in order if key(spec, dataset, repeat, v) not in prior]
                if todo: jobs.append((spec, dataset, repeat, todo))
    cpus = physical_cpus()[:args.workers]
    if not cpus: raise RuntimeError('No CPUs available')
    print(f'{len(jobs)} matched groups, {sum(len(j[3]) for j in jobs)} runs, CPUs {cpus}', flush=True)
    ctx = mp.get_context('spawn'); queue = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(cpu, jobs[i::len(cpus)], queue)) for i, cpu in enumerate(cpus)]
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
            print(f"{len(prior)} {row['dataset']} {row['family']} n={row['n']} seed={row['seed']} {row['variant']} {row['status']} {row['wall_s']:.3f}s", flush=True)
    for proc in procs: proc.join()
    summarize(list(prior.values()), args.output, VARIANTS)
    print(f'finished {len(prior)} rows', flush=True)


if __name__ == '__main__':
    main()
