"""Run differential-drive CBS followed by closed-loop tracking on the same maps."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist

from formation.bary_prune.curve_lattice import build_lattice
from formation.bary_prune.curve_cbs import CurveCBS
from formation.bary_prune.curve_tracking import track_and_audit

BOUNDS = (0., 8., 0., 6.)
RADIUS = .20
SPACING = .5
DT = 1.
# Same map and start positions for all solver variants and team sizes.
SCENES = {
    'gaps': ([(3.05, 2.5, .15), (4.3, 3.5, .14)],
             [(3.55, 3.85, 1.35, 1.65), (2.8, 3.1, 4.34, 4.66)]),
    'staggered': ([(3.15, 2., .21), (4.3, 3.5, .18)],
                  [(3.60, 3.88, 1.35, 1.65), (2.84, 3.10, 4.35, 4.65)]),
    'shear': ([(3.05, 2.5, .15), (4.3, 3.5, .14)],
              [(3.55, 3.85, 1.35, 1.65), (2.8, 3.1, 4.34, 4.66)]),
}


def configuration(n, scene):
    # Row and column offsets keep the physical member spacing at 1 m.
    rows = np.arange(n // 2) - (n // 2 - 1) // 2
    xy = np.array([(1.5 + x, 2. + y) for y in rows for x in (-.5, .5)])
    template = xy - xy.mean(axis=0)
    target = xy + [4.5, .5]
    if scene == 'shear':
        target[:, 0] += .5 * (xy[:, 1] - 2.)
    return template, xy, target


def geometry_metrics(trace, centers):
    xy = trace[:, :, :2]
    initial = pdist(xy[0])
    change = max(float(np.max(np.abs(pdist(p) - initial))) for p in xy)
    def inside(points):
        try:
            planes = ConvexHull(points).equations
        except QhullError:
            # A collinear formation has no two-dimensional interior.
            return np.zeros(len(centers), dtype=bool)
        return np.all(centers @ planes[:, :2].T + planes[:, 2] < -1e-7, axis=1)
    entered = np.logical_or.reduce([inside(p) for p in xy])
    traversed = entered & ~inside(xy[0]) & ~inside(xy[-1])
    return dict(obstacle_centers_traversed=int(traversed.sum()), max_pair_distance_change_m=change)


def run(job):
    out, scene, n, variant, budget, epsilon = job
    dest = Path(out) / f'{scene}_{n}_{variant}'
    dest.mkdir(parents=True, exist_ok=True)
    template, xy, target = configuration(n, scene)
    circles, boxes = SCENES[scene]
    start = perf_counter()
    lattice = build_lattice(BOUNDS, circles, boxes, SPACING, DT, RADIUS)
    build_s = perf_counter() - start
    starts = [lattice.node(*p, 0) for p in xy]
    goals = [lattice.node(*p, 1) for p in target]
    start = perf_counter()
    solver = CurveCBS(lattice, template, starts, goals, epsilon, RADIUS, start + budget,
                      grouped=variant == 'group')
    status, paths, T = solver.solve()
    planning_s = perf_counter() - start
    row = dict(scene=scene, n=n, variant=variant, status=status, T=T, build_s=build_s,
               planning_s=planning_s, full_planning_s=build_s+planning_s, success=False)
    data = dict(bounds=BOUNDS, circles=circles, boxes=boxes, radius=RADIUS, spacing=SPACING,
                dt=DT, epsilon=epsilon, search_budget_s=budget, template=template.tolist(),
                starts_xyyaw=lattice.nodes[starts].tolist(), goals_xyyaw=lattice.nodes[goals].tolist(),
                paths=paths, stats=dict(solver.s))
    if paths is not None:
        begin = perf_counter()
        audit, trace = track_and_audit(lattice, paths, template, epsilon, RADIUS, BOUNDS, circles, boxes)
        centers = np.array([(x, y) for x, y, _ in circles] +
                           [((a+b)/2, (c+d)/2) for a,b,c,d in boxes])
        actions = [lattice.primitives[p] for seq in paths for p in seq]
        row.update(success=audit['success'], curved_actions=sum(bool(p.v and p.w) for p in actions),
                   goal_error_m=audit['goal_position_error_max_m'],
                   affine_upper_m=audit['tracked']['continuous_affine_error_upper_m'],
                   min_clearance_m=min(audit['tracked']['continuous_clearance_lower_bound_m'].values()),
                   **geometry_metrics(trace['actual'], centers))
        data['audit'] = audit
        data['tracking_and_audit_s'] = perf_counter() - begin
        np.savez_compressed(dest / 'trajectory.npz', **trace)
    else:
        for filename in ('trajectory.npz', 'planned.png', 'tracked.png'):
            (dest / filename).unlink(missing_ok=True)
    for name in ('ct_popped', 'replans', 'affine_conflicts', 'affine_interior_conflicts',
                 'collision_interior_conflicts', 'grouped_splits', 'grouped_interior_splits'):
        row[name] = solver.s[name]
    (dest / 'run.json').write_text(json.dumps({**data, **row}, indent=2)+'\n')
    print(scene, n, variant, status, T, round(planning_s, 3), row['success'], flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results/curve_cbs'))
    parser.add_argument('--scenes', nargs='+', choices=SCENES, default=list(SCENES))
    parser.add_argument('--robots', nargs='+', type=int, choices=[4,6,8], default=[4,6,8])
    parser.add_argument('--variants', nargs='+', choices=['group', 'point'], default=['group','point'])
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--budget', type=float, default=20.)
    parser.add_argument('--epsilon', type=float, default=.23)
    args = parser.parse_args()
    jobs = [(args.out, *params, args.budget, args.epsilon)
            for params in product(args.scenes, args.robots, args.variants)]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(run, jobs))
    with (args.out/'summary.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=dict.fromkeys(k for row in rows for k in row))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
