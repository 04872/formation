"""Counterfactual adaptive split audit on original-policy witness branches.

Each parent has a checked feasible joint witness. The original policy selects the
first child preserving that witness; the alternative is evaluated at the same
parent without changing the trace. No witness is passed to the solver itself.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from formation.bary_prune.group_split import GroupSplitCBS
from scripts.diagnostics.audit_bary_prune import check_solution
from scripts.experiments.benchmark_affine_window import make_case

OUT = Path('results/affine_adaptive_split/branch_conflicts.json')


def preserves(witness, i, bans):
    return not any(witness[h][i] == v and (u == -1 or witness[h-1][i] == u)
                   for h, u, v in bans)


def trace(case, witness):
    T = len(witness) - 1
    p = GroupSplitCBS(case, True, perf_counter() + 120, policy='original', measure=True)
    p.paths, p.reach, p.reach_ids = {}, {}, {}
    constraints = [frozenset() for _ in range(case.n)]
    paths = [p.plan(i, constraints[i], T) for i in range(case.n)]
    events = []
    while (conflict := p.conflict(paths)) is not None:
        k, split = conflict
        capture = []
        p.split_observer = capture.append
        original = p.split_bans(constraints, paths, T, k, split)
        if capture:
            data = capture[0]
            adaptive = data['bans']['adaptive']
            assert original == data['bans']['original']
            # Certify coverage of the known legal solution under both policies.
            assert any(preserves(witness, i, bans) for i, bans in original)
            assert any(preserves(witness, i, bans) for i, bans in adaptive)
            old, new = dict(original), dict(adaptive)
            reachable = {i: set(map(int, ids)) for i, ids in zip(data['agents'], data['vertices'])}
            old_effective = sum(bool(reachable[i] - {v for _, _, v in b}) for i, b in original)
            new_effective = sum(bool(reachable[i] - {v for _, _, v in b}) for i, b in adaptive)
            pairs = []
            xy = np.asarray([case.points[i][paths[i][k]] for i in range(case.n)])
            residual = p.fit.circuits @ (xy - xy[0])
            index = np.flatnonzero(np.linalg.norm(residual, axis=1) > p.fit.epsilon + 1e-10)[0]
            weights = p.fit.circuits[index]
            direction = residual[index] / np.linalg.norm(residual[index])
            for i in old.keys() & new.keys():
                ob = {v for _, _, v in old[i]}
                nb = {v for _, _, v in new[i]}
                gained = ob - nb
                lost = nb - ob
                record = dict(agent=i, old_bans=len(ob), adaptive_bans=len(nb),
                              newly_allowed=sorted(gained), newly_banned=sorted(lost),
                              old_effective=bool(reachable[i]-ob),
                              adaptive_effective=bool(reachable[i]-nb))
                old_route = p.plan(i, constraints[i] | old[i], T)
                record['original_path_exists'] = old_route is not None
                if old_route is not None:
                    before = list(paths)
                    before[i] = old_route
                    old_pose = np.asarray([case.points[j][before[j][k]] for j in range(case.n)])
                    old_projection = float(np.dot(weights @ (old_pose - xy[0]), direction))
                    record['original_projection'] = old_projection
                    record['original_same_projection_violated'] = old_projection > p.fit.epsilon
                route = p.plan(i, constraints[i] | new[i], T)
                record['adaptive_path_exists'] = route is not None
                if route is not None:
                    after = list(paths)
                    after[i] = route
                    pose = np.asarray([case.points[j][after[j][k]] for j in range(case.n)])
                    projection = float(np.dot(weights @ (pose - xy[0]), direction))
                    record['projection'] = projection
                    record['same_projection_violated'] = projection > p.fit.epsilon
                    record['returns_original_box'] = all((k, -1, after[j][k]) in b for j, b in original)
                    record['adaptive_vertex'] = int(route[k])
                    record['originally_banned_vertex'] = (k, -1, route[k]) in old[i]
                pairs.append(record)
            events.append(dict(k=k, support=list(data['agents']),
                               original_children=len(original), adaptive_children=len(adaptive),
                               original_effective=old_effective, adaptive_effective=new_effective,
                               reduced_effective=new_effective < old_effective, pairs=pairs))
        for i, bans in original:
            if preserves(witness, i, bans):
                constraints[i] |= bans
                paths[i] = p.plan(i, constraints[i], T)
                assert paths[i] is not None
                break
        else:
            raise AssertionError('original split lost witness')
    check_solution(case, list(zip(*paths)), case.epsilon)
    return events


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    seen, cases, totals = set(), [], Counter()
    if args.holdout:
        source = Path('results/affine_adaptive_split/pilot/runs.jsonl')
        records = [json.loads(line) for line in source.read_text().splitlines()]
        records = [r for r in records if r.get('dataset') == 'holdout'
                   and r.get('status') == 'success' and r.get('audit_status') == 'pass'
                   and r.get('variant') in ('original', 'skip', 'adaptive', 'triangle')]
        priority = {'original': 0, 'skip': 1, 'adaptive': 2, 'triangle': 3}
        records.sort(key=lambda r: (priority[r['variant']], r.get('repeat', 0)))
        output = Path('results/affine_adaptive_split/holdout_branch_conflicts.json')
    else:
        root = Path('results/affine_window_cbs/paired')
        records = [json.loads(line) for filename in ('runs.jsonl', 'connected_forests.jsonl')
                   for line in (root / filename).read_text().splitlines()]
        records = [r for r in records if r.get('variant') == 'triangle'
                   and r.get('status') == 'success' and r.get('mode') == 'incremental'
                   and r['family'] != 'pentagon']
        output = OUT
    for r in records:
        spec = {key: r[key] for key in ('family', 'n', 'density', 'seed', 'epsilon')}
        key = tuple(spec.values())
        if key in seen:
            continue
        seen.add(key)
        case = make_case(spec)
        check_solution(case, r['path'], case.epsilon)
        events = trace(case, r['path'])
        for e in events:
            totals['certified_parent_events'] += 1
            totals['reduced_effective_parents'] += e['reduced_effective']
            for pair in e['pairs']:
                prefix = 'reduced_' if e['reduced_effective'] else 'other_'
                totals[prefix+'paired_members'] += 1
                totals[prefix+'strictly_weaker'] += bool(pair['newly_allowed']) and not pair['newly_banned']
                totals[prefix+'has_newly_allowed'] += bool(pair['newly_allowed'])
                totals[prefix+'has_newly_banned'] += bool(pair['newly_banned'])
                if pair['original_path_exists']:
                    totals[prefix+'original_replanned_paths'] += 1
                    totals[prefix+'original_same_projection_violations'] += pair['original_same_projection_violated']
                if pair['adaptive_path_exists']:
                    totals[prefix+'replanned_paths'] += 1
                    totals[prefix+'same_projection_violations'] += pair['same_projection_violated']
                    totals[prefix+'original_box_returns'] += pair['returns_original_box']
                    totals[prefix+'newly_allowed_vertex_used'] += pair['originally_banned_vertex']
        cases.append(dict(**spec, witness_variant=r['variant'], T=len(r['path'])-1, events=events))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(description=__doc__, cases=cases, totals=dict(totals)), indent=2))
    print(json.dumps(dict(case_count=len(cases), totals=dict(totals)), indent=2))


if __name__ == '__main__':
    main()
