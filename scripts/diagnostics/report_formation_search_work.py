"""Pair search counters at the 90 s cutoff and check all successful hard makespans."""
import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict

from .report_formation_comparison import DEFAULT_ROOT, TOLERANCES, name, read, values

COUNTERS = ('ct_popped', 'ct_expanded', 'low_expanded', 'replans', 'affine_splits',
            'affine_enlarged_splits', 'cert_s', 'cert_calls', 'cert_raised')


def export(root, which, data):
    if data:
        with (root / which).open('w', newline='') as f:
            writer = csv.DictWriter(f, data[0].keys())
            writer.writeheader()
            writer.writerows(data)


def check_feasible_bounds(root):
    """Every audited route is a makespan upper bound at each tolerance it meets."""
    by_problem = defaultdict(list)
    for file in (root/'audit').glob('*.json'):
        row = read(file)
        if row['metrics']['safe'] is True:
            by_problem[row['id'], row['space']].append(row)
    checks = []
    for (case_id, space), rows in sorted(by_problem.items()):
        for eps in TOLERANCES:
            passed = f'pass_e{round(100*eps):03d}'
            feasible = [r for r in rows if r['metrics'][passed] is True]
            if not feasible:
                continue
            witness = min(feasible, key=lambda r: (r['reported_T'], r['method']))
            native = next((r['reported_T'] for r in rows if r['method']=='native20'), None)
            for solution in feasible:
                if solution['epsilon'] != eps:
                    continue
                makespan = solution['reported_T']
                checks.append(dict(case_id=case_id, space=space, epsilon=eps,
                                   method=solution['method'], reported_T=makespan,
                                   feasible_upper=witness['reported_T'], witness=witness['method'],
                                   no_affine_lower=native,
                                   consistent=(native is None or native <= makespan)
                                              and makespan <= witness['reported_T']))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    root = parser.parse_args().root
    cases = read(root/'cases.json')
    pairs, disagreements, checks = [], [], []
    for case in cases:
        for eps in TOLERANCES:
            runs = {}
            for method in ('A', 'B', 'C', 'D', 'full'):
                file = name(case['id'], 'line', method, eps)
                raw = read(root/'raw'/file)
                if raw is None:
                    continue
                outcome = values(raw, read(root/'audit'/file), eps, 90.)
                if outcome['returned'] and outcome['qualified'] is False:
                    disagreements.append(dict(case_id=case['id'], epsilon=eps,
                                              kind='failed trajectory audit', method=method))
                runs[method] = raw, outcome
            times = {m: r[0]['T'] for m,r in runs.items() if r[1]['qualified'] is True}
            checks.append(dict(case_id=case['id'], epsilon=eps, n_complete=len(runs),
                               n_qualified=len(times), n_distinct_T=len(set(times.values()))))
            if len(set(times.values())) > 1:
                disagreements.append(dict(case_id=case['id'], epsilon=eps, kind='makespan disagreement',
                                          methods=times))
            for l,r in (('A','B'),('C','D'),('D','full')):
                if l not in runs or r not in runs:
                    continue
                left, lv = runs[l]
                right, rv = runs[r]
                if not left['counters'] or not right['counters']:
                    continue
                row = dict(case_id=case['id'], map_id=case['map_id'], n=case['n'],
                           density=case['density'], epsilon=eps, comparison=f'{l}/{r}',
                           both_qualified=lv['qualified'] is True and rv['qualified'] is True,
                           left_status=left['status'], right_status=right['status'])
                for side,raw in (('left',left),('right',right)):
                    row.update({f'{side}_{k}':raw['counters'].get(k,0) for k in COUNTERS})
                pairs.append(row)
    totals=[]
    for eps in TOLERANCES:
        for pair in ('A/B','C/D','D/full'):
            data=[r for r in pairs if r['epsilon']==eps and r['comparison']==pair]
            qualified=[r for r in data if r['both_qualified']]
            subsets={'both_qualified': qualified, 'both_counters_available': data}
            if pair in ('A/B','C/D'):
                subsets['both_qualified_without_baseline_affine_split']=[
                    r for r in qualified if r['left_affine_splits']==0]
                subsets['both_qualified_with_baseline_affine_split']=[
                    r for r in qualified if r['left_affine_splits']>0]
            for subset,rows in subsets.items():
                totals.append(dict(epsilon=eps, comparison=pair, subset=subset,
                                   n=len(rows), maps=len({r['map_id'] for r in rows}),
                                   fewer_ct=sum(r['right_ct_expanded']<r['left_ct_expanded'] for r in rows),
                                   same_ct=sum(r['right_ct_expanded']==r['left_ct_expanded'] for r in rows),
                                   more_ct=sum(r['right_ct_expanded']>r['left_ct_expanded'] for r in rows),
                                   **{key:sum(r[key] for r in rows) for key in
                                      [f'{side}_{k}' for side in ('left','right') for k in COUNTERS]}))
    export(root,'comparison_search_work.csv',pairs)
    export(root,'comparison_search_totals.csv',totals)
    export(root,'comparison_hard_T_checks.csv',checks)
    bounds = check_feasible_bounds(root)
    export(root,'comparison_feasible_bounds.csv',bounds)
    disagreements.extend(dict(**row, kind='audited feasible bounds') for row in bounds if not row['consistent'])
    (root/'comparison_hard_exceptions.json').write_text(json.dumps(disagreements,indent=2)+'\n')


if __name__ == '__main__':
    main()
