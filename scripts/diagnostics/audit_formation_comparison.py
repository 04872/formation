"""Independent checks for synchronous straight-line formation trajectories.

Paths contain one sequence of lattice primitive IDs per agent. Shorter paths
are padded with stationary goal positions. A lattice built by build_lattice
already certifies static-obstacle clearance for each of its primitives; supply
case geometry to independently recheck it as well.
"""
from itertools import combinations

import numpy as np
from scipy.sparse import csc_matrix
import clarabel


def _segment_distance(a, b):
    d = b - a
    dd = float(d @ d)
    t = np.clip(-float(a @ d) / dd, 0., 1.) if dd else 0.
    return float(np.linalg.norm(a + t * d))


def _fit_error(template, points):
    """Return minimax fit and a numerical optimality gap, in metres."""
    design = np.column_stack((np.ones(len(template)), template))
    u, s, _ = np.linalg.svd(design, full_matrices=True)
    rank = np.linalg.matrix_rank(design)
    null = u[:, rank:]
    if not null.shape[1]:
        return 0., 0.
    if null.shape[1] == 1:
        w = null[:, 0]
        return float(np.linalg.norm(w @ points) / np.abs(w).sum()), 0.
    # SOCP: each cone is (t, point_i - design_i @ beta).
    cols = 2 * design.shape[1] + 1
    matrix = np.zeros((3 * len(points), cols))
    rhs = np.zeros(3 * len(points))
    for i, row in enumerate(design):
        matrix[3*i, -1] = -1.
        matrix[3*i+1, :-1:2] = row
        matrix[3*i+2, 1:-1:2] = row
        rhs[3*i+1:3*i+3] = points[i]
    objective = np.zeros(cols)
    objective[-1] = 1.
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = settings.tol_feas = settings.tol_gap_rel = 1e-10
    solution = clarabel.DefaultSolver(csc_matrix((cols, cols)), objective,
        csc_matrix(matrix), rhs, [clarabel.SecondOrderConeT(3)] * len(points), settings).solve()
    if str(solution.status) not in ('Solved', 'AlmostSolved'):
        raise RuntimeError(f'minimax affine SOCP failed: {solution.status}')
    beta = np.asarray(solution.x[:-1]).reshape(-1, 2)
    upper = float(np.linalg.norm(points - design @ beta, axis=1).max())
    return upper, max(0., upper - float(solution.obj_val_dual))


def _geometry(case):
    if case is None:
        return None
    if isinstance(case, dict):
        bounds = case.get('bounds')
        obs = case.get('circles', case.get('obstacles', []))
        boxes = case.get('boxes', [])
        if isinstance(obs, dict):
            boxes = obs.get('boxes', boxes)
            obs = obs.get('circles', [])
        elif len(obs) == 2 and all(isinstance(x, (tuple, list)) for x in obs) and all(
                len(x) == 0 or isinstance(x[0], (tuple, list, np.ndarray)) for x in obs):
            obs, boxes = obs
        return bounds, obs, boxes
    return case.bounds, case.obstacles, case.metadata.get('boxes', [])


def audit_line(lat, template, starts, goals, paths, radius, case=None):
    """Audit edge connectivity, continuous disc clearance, goals and metrics.

    ``case`` may specify bounds, obstacles (circles), and boxes, or obstacles
    as the pair (circles, boxes). Without it, static clearance uses the lattice's
    own obstacle-certified outgoing primitives, reported explicitly below.
    """
    n = len(starts)
    if len(goals) != n or len(paths) != n or len(template) != n or not n:
        raise ValueError('template, terminals and paths must have equal nonzero length')
    template = np.asarray(template, dtype=float)
    T = max(map(len, paths))
    positions = np.empty((T + 1, n, 2))
    edge_ok = goal_ok = True
    for i, route in enumerate(paths):
        state = int(starts[i])
        positions[0, i] = lat.nodes[state, :2]
        for t, pid in enumerate(route):
            if not isinstance(pid, (int, np.integer)) or not 0 <= pid < len(lat.primitives):
                raise ValueError(f'invalid primitive id for agent {i} at time {t}')
            p = lat.primitives[pid]
            if abs(p.w) > 1e-12:
                raise ValueError('audit_line requires straight-line primitives')
            if p.start != state or pid not in lat.outgoing[state]:
                edge_ok = False
            start = p.pose(0.)[:2]
            end = p.pose(p.dt)[:2]
            if abs(end[0]-start[0]) > 1e-9 and abs(end[1]-start[1]) > 1e-9:
                raise ValueError('audit_line requires axis-aligned primitives')
            if not np.allclose(start, lat.nodes[p.start, :2], atol=1e-8, rtol=0) or not np.allclose(
                    end, lat.nodes[p.end, :2], atol=1e-8, rtol=0):
                edge_ok = False
            state = p.end
            positions[t+1, i] = end
        goal_ok &= state == int(goals[i])
        positions[len(route)+1:, i] = positions[len(route), i]
    min_pair = float('inf')
    for t in range(max(T, 1)):
        a, b = positions[t], positions[min(t+1, T)]
        for i, j in combinations(range(n), 2):
            min_pair = min(min_pair, _segment_distance(a[i]-a[j], b[i]-b[j])-2*radius)
    geom = _geometry(case)
    min_obs = float('inf')
    if geom is not None:
        bounds, circles, boxes = geom
        for t in range(max(T, 1)):
            for a, b in zip(positions[t], positions[min(t+1, T)]):
                if bounds is not None:
                    xmin, xmax, ymin, ymax = bounds
                    min_obs = min(min_obs, a[0]-xmin-radius, xmax-a[0]-radius,
                                  a[1]-ymin-radius, ymax-a[1]-radius,
                                  b[0]-xmin-radius, xmax-b[0]-radius,
                                  b[1]-ymin-radius, ymax-b[1]-radius)
                for x, y, r in circles:
                    center = np.array([x, y])
                    min_obs = min(min_obs, _segment_distance(a-center, b-center)-r-radius)
                for x0, x1, y0, y1 in boxes:
                    low, high = np.minimum(a, b), np.maximum(a, b)
                    dx = max(x0-high[0], low[0]-x1, 0.)
                    dy = max(y0-high[1], low[1]-y1, 0.)
                    min_obs = min(min_obs, float(np.hypot(dx, dy))-radius)
    fits = [_fit_error(template, p) for p in positions]
    goal_xy = lat.nodes[np.asarray(goals, dtype=int), :2]
    offsets = positions - goal_xy[None, :, :]
    deviations = offsets - np.median(offsets, axis=1, keepdims=True)
    pair_ok = min_pair >= -1e-9
    obstacle_ok = min_obs >= -1e-9
    return dict(safe=bool(edge_ok and goal_ok and pair_ok and obstacle_ok),
                edge_ok=bool(edge_ok), goal_ok=bool(goal_ok), pair_ok=bool(pair_ok),
                obstacle_ok=bool(obstacle_ok),
                obstacle_check='geometry' if geom is not None else 'lattice_certified_edges',
                min_pair_margin_m=None if np.isinf(min_pair) else float(min_pair),
                min_obstacle_margin_m=None if np.isinf(min_obs) else float(min_obs),
                affine_max_m=float(max(x[0] for x in fits)),
                affine_optimality_gap_m=float(max(x[1] for x in fits)),
                formation_l1_sum=float(np.abs(deviations).sum()), T=int(T))


def replay_parent(case, witness, family, epsilon, budget=20., quota=20):
    """Replay paired single/group splits at CT parents retaining witness feasibility.

    The search trajectory is the ungrouped solver. Every tested child retains
    the *same* complete feasible witness at its current makespan. Both replans
    see identical parent routes and constraints; only the branch ban differs.
    """
    from time import perf_counter
    from collections import Counter
    from formation.bary_prune.ebc_cbs import EBCCBS
    from formation.bary_prune.maif20 import CBSM
    from scripts.experiments.formation_cbs_cases import line_lattice, node_ids, LINE_RADIUS

    lat = line_lattice(case)
    starts = node_ids(lat, case['starts'], True)
    goals = node_ids(lat, case['goals'], True)
    template = np.asarray(case['template'], dtype=float)
    checked = audit_line(lat, template, starts, goals, witness, LINE_RADIUS, case)
    if not checked['safe'] or checked['affine_max_m'] > epsilon + 1e-7:
        raise ValueError('witness must be a safe, affine-feasible complete solution')
    deadline = perf_counter() + budget
    base = CBSM if family == '2020' else EBCCBS
    if family not in ('2020', '2025'):
        raise ValueError('family must be 2020 or 2025')

    class Replay(base):
        def _inspect(self, kind, constraints, paths, bound, step, arg, singles):
            if (kind != 'affine' or arg.weights is None or arg.direction is None
                    or self.remaining <= 0 or max(map(len, witness)) > bound):
                return
            full_witness = self._pad(tuple(map(tuple, witness)), bound)
            def obeys(route, bans):
                return all((t, -1, pid) not in bans for t, pid in enumerate(route, 1))
            if not all(obeys(route, ban) for route, ban in zip(full_witness, constraints)):
                return
            self.counts['feasible_parents'] += 1
            if kind == 'collision':
                groups = self.probe._pair_split(constraints, paths, bound, step, arg)
            else:
                groups = self.probe._affine_split(constraints, paths, bound, step, arg)
            for (i, single), (j, group) in zip(singles, groups):
                if self.remaining <= 0:
                    break
                if i != j or not single <= group:
                    raise RuntimeError('grouped branch must contain matching single branch')
                if single == group or not obeys(full_witness[i], constraints[i] | group):
                    continue
                self.remaining -= 1
                outcomes = []
                for bans in (single, group):
                    if family == '2020':
                        route = self.probe._low(i, constraints[i] | bans, bound, paths)
                    else:
                        route = self.probe._replan(i, constraints[i] | bans, bound, paths)
                    if route is None:
                        raise RuntimeError('a witness-feasible child was declared infeasible')
                    horizon = max(bound, len(route))
                    new = paths[:i] + (route,) + paths[i+1:]
                    padded = self._pad(new, horizon)
                    conflicts = [self._check(ids) for ids in zip(*padded)]
                    outcomes.append(dict(route_length=len(route), horizon=horizon,
                                         conflict_count=sum(x is not None for x in conflicts),
                                         same_time_conflict=bool(conflicts[step-1] is not None),
                                         route=list(route)))
                    points = np.array([lat.primitives[r[step-1]].pose(arg.time)[:2] for r in padded])
                    residual = float(arg.weights @ (points - points[0]) @ arg.direction)
                    outcomes[-1]['projection_residual_m'] = residual
                    outcomes[-1]['projection_repeated'] = bool(residual > epsilon + 1e-9)
                event = dict(kind=kind, step=int(step), agent=int(i), bound=int(bound),
                             single_count=len(single), group_count=len(group),
                             local_time=float(arg.time), weights=arg.weights.tolist(),
                             direction=arg.direction.tolist(), threshold_m=float(epsilon + 1e-9),
                             parent_constraints=[sorted(b) for b in constraints],
                             parent_paths=[list(r) for r in paths],
                             single_bans=sorted(single), group_bans=sorted(group),
                             witness=[list(r) for r in full_witness],
                             single=outcomes[0], group=outcomes[1])
                self.events.append(event)
                self.counts['paired_feasible_children'] += 1
                self.counts['single_projection_repeated'] += outcomes[0]['projection_repeated']
                self.counts['group_projection_repeated'] += outcomes[1]['projection_repeated']
                self.counts['single_only_projection_repeated'] += (outcomes[0]['projection_repeated'] and not outcomes[1]['projection_repeated'])
                self.counts['group_only_projection_repeated'] += (outcomes[1]['projection_repeated'] and not outcomes[0]['projection_repeated'])

        def _pair_split(self, constraints, paths, bound, step, agents):
            branches = super()._pair_split(constraints, paths, bound, step, agents)
            self._inspect('collision', constraints, paths, bound, step, agents, branches)
            return branches

        def _affine_split(self, constraints, paths, bound, step, conflict):
            branches = super()._affine_split(constraints, paths, bound, step, conflict)
            self._inspect('affine', constraints, paths, bound, step, conflict, branches)
            return branches

    opts = dict(polyline=True, grouped=False)
    if family == '2020':
        opts['hard'] = True
    settings = (lat, template, starts, goals, epsilon, LINE_RADIUS, deadline)
    solver = Replay(*settings, **opts)
    opts['grouped'] = True
    solver.probe = base(*settings, **opts)
    solver.remaining, solver.events, solver.counts = quota, [], Counter()
    status, _, _ = solver.solve()
    return dict(case_id=case['id'], map_id=case['map_id'], family=family, epsilon=epsilon,
                status=status, budget_s=budget, quota=quota, counts=dict(solver.counts),
                events=solver.events, witness_T=checked['T'])


def main():
    import argparse
    import json
    from pathlib import Path
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('results/formation_cbs_comparison'))
    p.add_argument('--budget', type=float, default=1.)
    p.add_argument('--quota', type=int, default=5)
    p.add_argument('--epsilon', type=float, default=.23)
    p.add_argument('--family', choices=('2020','2025','both'), default='both')
    p.add_argument('--case-id', action='append')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--ready-only', action='store_true', help='require all five raw methods to have finished')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    cases = json.loads((args.root/'cases.json').read_text())
    if args.case_id:
        cases = [c for c in cases if c['id'] in args.case_id]
    tag = f'e{round(args.epsilon*100):03}'
    methods = ('full', 'A', 'B', 'C', 'D')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    families = ('2020', '2025') if args.family == 'both' else (args.family,)
    done = set()
    if args.resume and args.out.exists():
        for line in args.out.read_text().splitlines():
            record = json.loads(line)
            done.add((record['case_id'], record['family']))
    with args.out.open('a' if args.resume else 'w') as out:
        for case in cases:
            if all((case['id'], family) in done for family in families):
                continue
            candidates = []
            completed = 0
            for method in methods:
                file = args.root/'raw'/f"{case['id']}__line__{method}__{tag}.json"
                if file.exists():
                    completed += 1
                    result = json.loads(file.read_text())
                    if result.get('status') == 'success':
                        candidates.append((max(map(len, result['paths'])), method, result['paths']))
            if args.ready_only and completed < len(methods):
                continue
            for family in families:
                if (case['id'], family) in done:
                    continue
                if not candidates:
                    row = dict(case_id=case['id'], map_id=case['map_id'], family=family,
                               status='no_successful_witness')
                else:
                    _, witness_method, witness = min(candidates, key=lambda x: (x[0], x[1]))
                    row = replay_parent(case, witness, family, args.epsilon, args.budget, args.quota)
                    row['witness_method'] = witness_method
                out.write(json.dumps(row, allow_nan=False)+'\n')
                out.flush()

    rows = [json.loads(line) for line in args.out.read_text().splitlines()]
    coverage = {}
    for case in cases:
        entry = coverage.setdefault(case['map_id'], {'cases_total': 0, 'families': {}})
        entry['cases_total'] += 1
        for family in families:
            entry['families'].setdefault(family, {'processed': 0, 'with_witness': 0,
                'with_pairs': 0, 'sampled_parents': 0, 'paired_children': 0, 'single_projection_repeated': 0,
                'group_projection_repeated': 0, 'single_only_projection_repeated': 0,
                'group_only_projection_repeated': 0})
    for row in rows:
        if row['map_id'] not in coverage or row['family'] not in families:
            continue
        entry = coverage[row['map_id']]['families'][row['family']]
        entry['processed'] += 1
        entry['with_witness'] += row['status'] != 'no_successful_witness'
        counts = row.get('counts', {})
        entry['with_pairs'] += counts.get('paired_feasible_children', 0) > 0
        # Sibling agents may yield several paired replans at one CT parent.
        entry['sampled_parents'] += len({json.dumps([event['bound'], event['parent_constraints'],
                                                      event['parent_paths']], separators=(',', ':'))
                                         for event in row.get('events', [])})
        entry['paired_children'] += counts.get('paired_feasible_children', 0)
        for key in ('single_projection_repeated', 'group_projection_repeated',
                    'single_only_projection_repeated', 'group_only_projection_repeated'):
            entry[key] += counts.get(key, 0)
    totals = {}
    for family in families:
        items = [m['families'][family] for m in coverage.values()]
        totals[family] = {key: sum(item[key] for item in items) for key in items[0]} if items else {}
        totals[family]['maps_with_pairs'] = sum(item['with_pairs'] > 0 for item in items)
    args.out.with_suffix('.summary.json').write_text(json.dumps(
        {'epsilon': args.epsilon, 'budget_s': args.budget, 'quota': args.quota,
         'maps': coverage, 'totals': totals}, indent=2) + '\n')


if __name__ == '__main__':
    main()
