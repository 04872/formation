"""Replay both affine splits at the same CT parent with a known feasible continuation."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from formation.bary_prune.ebc_cbs import EBCCBS
from scripts.experiments.benchmark_ebc_cbs import BOUNDS, CASES, DT, RADIUS, SPACING, load_record
from scripts.experiments.benchmark_curve_cbs import build_lattice, configuration
from scripts.experiments.benchmark_cbs_space_ablation import verify


class ParentReplay(EBCCBS):
    def _affine_split(self, constraints, paths, bound, step, conflict):
        branches = super()._affine_split(constraints, paths, bound, step, conflict)
        if (bound != self.optimum or not self.remaining or conflict.weights is None
                or any(any((k,-1,p) in bans for k,p in enumerate(route,1))
                       for route,bans in zip(self.witness,constraints))):
            return branches
        self.remaining -= 1
        self.counts['feasible_parents'] += 1
        grouped = self.probe._affine_split(constraints, paths, bound, step, conflict)
        for (i, single), (j, group) in zip(branches, grouped):
            assert i == j and single <= group
            if single == group or any((k,-1,p) in group for k,p in enumerate(self.witness[i],1)):
                continue
            self.counts['paired_feasible_children'] += 1
            violations = []
            residuals = []
            for bans in (single, group):
                route = self.probe._replan(i, constraints[i] | bans, bound, paths)
                assert route is not None and len(route) <= bound
                new = self._pad(paths[:i]+(route,)+paths[i+1:], bound)
                points = np.array([self.lattice.primitives[r[step-1]].pose(conflict.time)[:2]
                                   for r in new])
                residual = float(conflict.weights @ (points-points[0]) @ conflict.direction)
                residuals.append(residual)
                violations.append(residual > self.epsilon+1e-9)
            self.counts['point_repeat'] += violations[0]
            self.counts['group_repeat'] += violations[1]
            self.counts['point_only_repeat'] += violations == [True,False]
            self.counts['group_only_repeat'] += violations == [False,True]
            if violations == [True,False] and self.example is None:
                self.example = dict(bound=bound,step=step,local_time=conflict.time,agent=i,
                                    agents=list(conflict.agents),residuals=residuals,
                                    weights=conflict.weights.tolist(),direction=conflict.direction.tolist(),
                                    constraints=[sorted(s) for s in constraints],paths=paths,
                                    single=sorted(single),group=sorted(group))
        return branches


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('results/ebc_cbs'))
    args = p.parse_args()
    results = []
    for space, scene, n, eps in [('line','shear',6,.1), ('line','staggered',6,.23),
                                 ('arc','random_crop',4,.23), ('arc','random_crop',4,.10),
                                 ('arc','shear',8,.23)]:
        for mode in ('body','body_affine'):
            name = f'{mode}_{space}_{scene}_{n}_{eps}_baseline.json'
            raw = load_record(args.out, name)
            if raw['status'] != 'success':
                results.append(dict(raw=name,status=raw['status']))
                continue
            template, _, _ = configuration(n,scene)
            lat = build_lattice(BOUNDS,*CASES[scene],SPACING,DT,RADIUS,polyline=space=='line')
            verify('arc',lat,raw['paths'],raw['starts'],raw['goals'],template,raw['T'],eps)
            settings = (lat,template,raw['starts'],raw['goals'],eps,RADIUS,perf_counter()+150)
            opts = dict(polyline=space=='line',affine_mc=mode=='body_affine')
            solver = ParentReplay(*settings,**opts)
            solver.probe = EBCCBS(*settings,grouped=True,**opts)
            solver.optimum, solver.witness = raw['T'], raw['paths']
            solver.remaining, solver.example, solver.counts = 150, None, Counter()
            status, _, T = solver.solve()
            assert status == 'success' and T == solver.optimum
            results.append(dict(raw=name,status=status,counts=solver.counts,example=solver.example))
    (args.out/'feasible_parents.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__ == '__main__':
    main()
