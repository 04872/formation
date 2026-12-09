"""Replay the archived eight-member conflict through the production CBS split."""
import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from formation.bary_prune.ebc_cbs import EBCCBS
from scripts.diagnostics.audit_formation_comparison import _fit_error
from scripts.experiments.formation_cbs_cases import DEFAULT_OUT, LINE_RADIUS, line_lattice, node_ids


def replay(root):
    case = next(c for c in json.loads((root/'cases.json').read_text()) if c['id'] == 'm28_n8_q1')
    with (root/'paired_parent_e023.jsonl').open() as records:
        row = next(r for r in map(json.loads, records)
                   if r['case_id'] == case['id'] and r['family'] == '2025')
    event = row['events'][3]
    i = event['agent']
    constraints = [frozenset(map(tuple, bans)) for bans in event['parent_constraints']]
    constraints[i] |= frozenset(map(tuple, event['single_bans']))
    routes = list(map(tuple, event['parent_paths']))
    routes[i] = tuple(event['single']['route'])
    bound = max(event['bound'], max(map(len, routes)))
    step = 15
    epsilon = row['epsilon']
    template = np.asarray(case['template'])
    lat = line_lattice(case)
    runs = {}
    for enabled in (False, True):
        solver = EBCCBS(lat, template, node_ids(lat, case['starts'], True),
                        node_ids(lat, case['goals'], True), epsilon, LINE_RADIUS,
                        float('inf'), grouped=True, point_dual=enabled)
        paths = solver._pad(routes, bound)
        actions = tuple(p[step-1] for p in paths)
        cf = solver._check(actions)
        assert cf.kind == 'affine' and cf.time == 0. and cf.weights is None
        before = solver.checker.cone_solves
        bans = solver._affine_split(constraints, paths, bound, step, cf)
        assert solver.checker.cone_solves == before
        vertices = {i: sorted({lat.primitives[a].end for k, _, a in side})
                    for i, side in bans}
        current = np.asarray([lat.primitives[a].start for a in actions])
        assert all(current[i] in ids for i, ids in vertices.items())
        result = dict(banned_vertices=vertices, detection_socps=before,
                      split_socps=solver.checker.cone_solves-before)
        if enabled:
            assert cf.dual is not None and solver.s['point_dual_splits'] == 1
            xy = lat.nodes[current, :2]
            origin = xy[0]
            support = tuple(vertices)
            result['quartet_max_fit_m'] = max(_fit_error(template[list(ids)], xy[list(ids)])[0]
                                            for ids in combinations(range(len(xy)), 4))
            result['full_fit_m'] = _fit_error(template, xy)[0]
            assert result['quartet_max_fit_m'] < epsilon < result['full_fit_m']
            # Independent primal minimax fits on the support verify each forbidden tuple.
            fits = [_fit_error(template[list(support)], lat.nodes[list(combo), :2])
                    for combo in product(*vertices.values())]
            result['checked_tuples'] = len(fits)
            result['min_fit_lower_m'] = min(upper-gap for upper, gap in fits)
            assert result['min_fit_lower_m'] > epsilon
            result['product_dual_lower_m'] = sum(float(np.min((lat.nodes[ids, :2]-origin) @ cf.dual[i]))
                                                 for i, ids in vertices.items())
            assert result['product_dual_lower_m'] > epsilon + 1e-9
        runs['on' if enabled else 'off'] = result
    return dict(case=case['id'], bound=bound, layer=step-1, epsilon=epsilon, runs=runs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_OUT)
    print(json.dumps(replay(parser.parse_args().root), indent=2))
