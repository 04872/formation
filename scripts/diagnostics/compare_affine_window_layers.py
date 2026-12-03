"""Offline same-CT-node comparison of window certificates and single layers."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from formation.bary_prune.affine_window import WindowCBS
from scripts.experiments.benchmark_affine_window import make_case


class Capture(WindowCBS):
    def __init__(self, *args, capture_limit=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.captured = []
        self.capture_limit = capture_limit

    def rejected(self, constraints, T, k):
        before = self.s['window_prunes']
        result = super().rejected(constraints, T, k)
        if self.s['window_prunes'] > before and (self.capture_limit is None or len(self.captured) < self.capture_limit):
            size = min(self.window_size, T-1)
            start = max(1, min(k - self.window_size // 2, T-size))
            self.captured.append((constraints, T, k, tuple(range(start, min(T, start+self.window_size)))))
        return result


def feasible_layer(case, vertices):
    """Convex-combination LP with iterative cuts; verify Euclidean residual."""
    n = case.n
    offsets = np.cumsum([0] + [len(v) for v in vertices])
    width = int(offsets[-1]) + 6
    eq = np.zeros((n, width))
    residual = np.zeros((2*n, width))
    design = np.column_stack((np.ones(n), case.template))
    for i, vs in enumerate(vertices):
        eq[i, offsets[i]:offsets[i+1]] = 1.
        for d in range(2):
            residual[2*i+d, offsets[i]:offsets[i+1]] = case.points[i][vs, d]
            residual[2*i+d, offsets[-1]+d*3:offsets[-1]+(d+1)*3] = -design[i]
    # Successive supporting halfspaces of the Euclidean error balls.
    # LP success alone is not evidence: the returned point is checked below.
    bound = max(0., case.epsilon - 1e-7)
    rows = []
    for i in range(n):
        for angle in np.arange(8)*np.pi/4:
            rows.append(np.cos(angle)*residual[2*i] + np.sin(angle)*residual[2*i+1])
    for _ in range(50):
        result = linprog(np.zeros(width), A_ub=np.asarray(rows),
                         b_ub=np.full(len(rows), bound), A_eq=eq, b_eq=np.ones(n),
                         bounds=[(0., None)]*int(offsets[-1])+[(None,None)]*6, method='highs')
        if not result.success:
            return None
        x = result.x
        mass_error = float(np.max(np.abs(eq @ x - 1.)))
        min_weight = float(np.min(x[:offsets[-1]]))
        errors = (residual @ x).reshape(n,2)
        norms = np.linalg.norm(errors, axis=1)
        max_error = float(np.max(norms))
        if mass_error <= 1e-8 and min_weight >= -1e-9 and max_error < case.epsilon-1e-9:
            break
        for i, error in enumerate(errors):
            if norms[i] >= case.epsilon-1e-9:
                unit = error / norms[i]
                rows.append(unit[0]*residual[2*i] + unit[1]*residual[2*i+1])
    else:
        return None
    return {'max_euclidean_residual': max_error, 'max_mass_error': mass_error,
            'min_weight': min_weight,
            'weights': [[float(z) for z in x[offsets[i]:offsets[i+1]]] for i in range(n)],
            'affine': x[offsets[-1]:].tolist()}


def inspect(case, saved):
    checker = WindowCBS(case, True, perf_counter() + 3600, window_size=1)
    checker.paths = {}; checker.reach = {}; checker.reach_ids = {}
    records = []
    for idx, (constraints, T, k, times) in enumerate(saved):
        checker.reach_ids = {}
        layers = []
        for h in times:
            graphs = checker._graphs(constraints, T, (h,))
            checker.deadline = perf_counter() + 30
            y = checker._dual(graphs, (h,))
            checker.s.clear()
            negative = y is not None and checker._verify(graphs, y, (h,))
            witness = None if negative else feasible_layer(case, [v[0][0] for v in graphs])
            cert = None
            if negative:
                cert = {'projected_dual': y.tolist(), 'normalizer': float(np.max(np.abs(y))),
                        'bound': checker.s['window_bound_first'],
                        'threshold': checker.s['window_threshold_first'], 'gap': checker.s['window_gap_first']}
            layers.append({'time': h, 'strict_rejection': bool(negative), 'dual_certificate': cert, 'feasible_witness': witness,
                           'vertices': [v[0][0] for v in graphs]})
        if any(x['strict_rejection'] for x in layers):
            category = 'single_layer_strict_rejection'
        elif all(x['feasible_witness'] is not None for x in layers):
            category = 'all_layers_primal_witness'
        else:
            category = 'undetermined'
        records.append({'index': idx, 'horizon': T, 'conflict_time': k, 'window': times,
                        'constraints': [sorted([list(b) for b in bans]) for bans in constraints],
                        'category': category, 'layers': layers})
    return records


def main():
    os.sched_setaffinity(0, {13})
    specs = [
        ({'family':'standard','n':5,'density':5,'epsilon':.3,'seed':1}, 30., None),
        ({'family':'extended_circle','n':6,'density':5,'epsilon':.3,'seed':11}, 2., 5),
        ({'family':'extended_circle','n':8,'density':5,'epsilon':.3,'seed':10}, 2., 5),
    ]
    output = {'method':'Capture actual window-pruned CT nodes during unchanged window propagation, then independently test each same-window layer. Feasible layer witnesses are sufficient convex-combination LP witnesses; unresolved is not infeasibility.',
              'cpu':13, 'selection':'standard seed 1 all pruned nodes in 30 s; extended circle first five pruned nodes, first matching n=6 and n=8 incremental window runs with nonzero window_prunes in runs.csv, 2 s search budget', 'cases':[]}
    for spec, timeout, limit in specs:
        start = perf_counter()
        case = make_case(spec)
        solver = Capture(case, True, start+timeout, window_size=3, capture_limit=limit)
        solver.propagate = True
        status, path, T = solver.solve(None)
        wall = perf_counter()-start
        result = {'spec':spec, 'search_budget_s':timeout, 'search_wall_s':wall, 'status':status,
                  'solution_T':T, 'search_counts':dict(solver.s), 'captured_count':len(solver.captured)}
        print('search',spec,'status',status,'prunes',solver.s['window_prunes'],'captured',len(solver.captured),flush=True)
        result['nodes'] = inspect(case, solver.captured)
        result['categories'] = dict(Counter(x['category'] for x in result['nodes']))
        output['cases'].append(result)
        target = Path('results/affine_window_cbs/paired/same_node.json')
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(json.dumps(output,indent=2)+'\n')
        print('analysis',result['categories'],flush=True)


def integral_layers():
    """Enumerate integral same-layer poses for every fully witnessed node."""
    from itertools import combinations, product
    from formation.bary_prune.search import AffineFit, NumericalAmbiguity
    path = Path('results/affine_window_cbs/paired/same_node.json')
    output = json.loads(path.read_text())
    for result in output['cases']:
        case = make_case(result['spec'])
        fit = AffineFit(case.template, case.epsilon)
        for node in result['nodes']:
            if node['category'] != 'all_layers_primal_witness':
                continue
            for layer in node['layers']:
                checked = collisions = ambiguous = 0
                found = None
                for ids in product(*layer['vertices']):
                    checked += 1
                    pose = np.asarray([case.points[i][v] for i, v in enumerate(ids)])
                    clearance = min(float(np.linalg.norm(pose[i]-pose[j]))
                                    for i, j in combinations(range(case.n), 2))
                    if clearance <= 2*case.radius:
                        collisions += 1
                        continue
                    try:
                        feasible = fit.cone_fit(pose)
                    except NumericalAmbiguity:
                        ambiguous += 1
                        continue
                    if feasible:
                        beta = np.asarray(fit.solver.get_solution().x[:6]).reshape(2,3).T
                        errors = np.linalg.norm(pose-fit.design@beta, axis=1)
                        found = {'vertex_ids': ids, 'affine': beta.tolist(),
                                 'euclidean_residuals': errors.tolist(),
                                 'max_residual': float(max(errors)),
                                 'min_pair_distance': clearance}
                        break
                layer['integral_check'] = {'status': 'found' if found else ('undetermined' if ambiguous else 'exhausted_no_solution'),
                                           'enumerated': checked, 'collision_rejections': collisions,
                                           'numerical_ambiguities': ambiguous, 'witness': found}
                print(result['spec'],node['index'],layer['time'],layer['integral_check']['status'],checked,flush=True)
    path.write_text(json.dumps(output, indent=2)+'\n')


if __name__ == '__main__':
    import sys
    os.sched_setaffinity(0, {13})
    if '--integral' in sys.argv:
        integral_layers()
    else:
        main()
