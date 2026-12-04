"""Explicit single-layer CBS examples for the degree bound and its trade-off."""
import json
from itertools import combinations, product
from pathlib import Path
from time import perf_counter

import numpy as np

from formation.bary_prune.cases import Case
from formation.bary_prune.group_split import GroupSplitCBS
from formation.bary_prune.search import AffineFit
from scripts.diagnostics.audit_bary_prune import check_solution


def example(n, repairs, *, center_error=False):
    square = np.array([[-10., -10.], [10., -10.], [-10., 10.], [10., 10.]])
    extra = np.array([[0., 0.], [5., 2.], [-5., 2.], [0., 6.]])
    template = np.vstack((square, extra[:n-4]))
    weights = (0.25, -0.25, -0.25, 0.25)
    midpoints = []
    for i, values in enumerate(repairs):
        error = 1.125 if i == 0 and not center_error else 0.
        midpoints.append([square[i] + [1., (error - v) / weights[i]] for v in values])
    # All positive-degree examples contain the undistorted translation at the
    # first vehicle's last vertex. Additional members follow that translation.
    for i in range(4, n):
        midpoints.append([template[i] + [1., 0.36 if i == 4 and center_error else 0.]])
    points = tuple(np.array([r, r + [2., 0.], *mid]) for r, mid in zip(template, midpoints))
    graphs = []
    for vertices in points:
        mid = tuple(range(2, len(vertices)))
        graphs.append((mid, mid) + ((0, 1),) * len(mid))
    return Case('adaptive_degree', template, points, tuple(graphs), (0,) * n, (1,) * n,
                np.empty((0, 3)), (-12, 14, -12, 16), .02, .125, 1., {})


def inspect(case, policy):
    solver = GroupSplitCBS(case, True, perf_counter()+30, policy=policy, measure=True)
    horizon = 2
    solver.paths, solver.reach, solver.reach_ids = {}, {}, {}
    constraints = tuple(frozenset() for _ in case.points)
    paths = [solver.plan(i, c, horizon) for i, c in enumerate(constraints)]
    k, split = solver.conflict(paths)
    prefiltered = solver.rejected(constraints, horizon, k)
    branches = solver.split_bans(constraints, paths, horizon, k, split)
    children = {}
    for i, bans in branches:
        child_path = solver.plan(i, bans, horizon)
        if child_path:
            child = paths.copy()
            child[i] = child_path
            state = tuple(p[k] for p in child)
            conflict = solver.conflict(child)
            children[i] = dict(mid_id=state[i], still_conflicting=conflict is not None,
                               bans=sorted(v for _, _, v in bans))
    legal, lost = 0, 0
    for state in product(*(range(2,len(p)) for p in case.points)):
        try:
            check_solution(case, [case.start, state, case.goal], case.epsilon)
        except ValueError:
            continue
        legal += 1
        lost += int(all((k,-1,state[i]) in bans for i,bans in branches))
    assert lost == 0
    planner = GroupSplitCBS(case, True, perf_counter()+30, policy=policy, measure=True)
    path = planner.horizon(horizon)
    assert bool(path) == bool(legal)
    if path:
        check_solution(case, path, case.epsilon)
    return dict(root_three_point_reject=prefiltered, proposed=len(branches), children=children,
                valid_midpoints=legal, missed_legal_midpoints=lost, complete_counters=dict(planner.s))


def main():
    cases = [(f'n{n}_b{b}', example(n, [[0.,1.125] if i<b else [0.] for i in range(4)]), b)
             for n in (4,8) for b in range(1,5)]
    cases.append(('n5_b0', example(5, [[0.]]*4,center_error=True), 0))
    cases.append(('weaker_one_child', example(4, [[0.,.56,1.125],[0.,.45,.8],[0.],[0.]]), 1))
    rows = {}
    for label, case, degree in cases:
        by_policy = {p:inspect(case,p) for p in ('original','skip','adaptive')}
        assert by_policy['adaptive']['proposed'] == degree
        assert not by_policy['adaptive']['root_three_point_reject']
        rows[label]=by_policy
    original = rows['weaker_one_child']['original']['children']
    adaptive = rows['weaker_one_child']['adaptive']['children']
    assert len(original)==2 and len(adaptive)==1
    assert not original[0]['still_conflicting'] and adaptive[0]['still_conflicting']
    # Five jointly active residual disks. Each four-member subset fits at .9.
    angles = 2*np.pi*np.arange(5)/5
    template = 10*np.column_stack((np.cos(angles), np.sin(angles)))
    errors = np.column_stack((np.cos(2*angles), np.sin(2*angles)))
    pose = template + errors
    subset_error = []
    for subset in combinations(range(5), 4):
        ids = list(subset)
        fit = AffineFit(template[ids], .9)
        subset_error.append(float(np.linalg.norm(fit.circuits[0] @ pose[ids])))
    assert max(subset_error) < .9 and not AffineFit(template, .9).feasible(pose[None])[0]
    rows['five_member_limit'] = dict(epsilon=.9, four_member_errors=subset_error,
                                     full_error=1., proof='second harmonic dual with five equal row norms')
    destination = Path('results/affine_adaptive_split/degree_examples.json')
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_text(json.dumps(rows,indent=2))


if __name__ == '__main__':
    main()
