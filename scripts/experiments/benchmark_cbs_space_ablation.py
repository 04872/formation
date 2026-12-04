"""Four-way CBS ablation on matched polyline and differential-drive map queries."""
import argparse
import csv
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from formation.bary_prune import certificate
from formation.bary_prune.cases import Case
from formation.bary_prune.curve_cbs import CurveCBS
from formation.bary_prune.curve_conflict import CurveChecker
from formation.bary_prune.group_split import GroupSplitCBS
from scripts.experiments.benchmark_curve_cbs import (
    BOUNDS, DT, RADIUS, SCENES, SPACING, build_lattice, configuration,
)

EPSILON = .23
METHODS = [(False, False), (True, False), (False, True), (True, True)]


class CachedCheck:
    """Same canonical position map and horizon-local decision table for both solvers."""
    def horizon(self, T):
        self.canonical = {}
        self.arrays = {}
        self.decisions = {}
        before = self.s.copy()
        start = perf_counter()
        outcome = 'interrupted'
        try:
            result = super().horizon(T)
            outcome = 'found' if result is not None else 'exhausted'
            return result
        finally:
            self.by_horizon.append(dict(T=int(T), outcome=outcome, seconds=perf_counter()-start,
                                        counters=dict(self.s-before)))

    def rejected(self, constraints, T, k):
        if not self.use_three:
            return False
        begin = perf_counter()
        self.s['cert_calls'] += 1
        try:
            rows = [self.state_layers(i,b,T) for i,b in enumerate(constraints)]
            for h in [k]+[t for t in range(T+1) if t != k]:
                self.clock()
                parts = []
                for row in rows:
                    ids = row[h]
                    if ids not in self.canonical:
                        self.canonical[ids] = tuple(sorted({self.xy_index[v] for v in ids}))
                    parts.append(self.canonical[ids])
                key = (h, tuple(parts))
                if key in self.decisions:
                    reject = self.decisions[key]
                    self.s['cert_cache_hits'] += 1
                else:
                    for part in parts:
                        if part not in self.arrays:
                            self.arrays[part] = self.xy[list(part)]
                    reject = certificate.rejected(self.basis, [self.arrays[p] for p in parts],
                                                  self.cert_epsilon, deadline=self.deadline)
                    self.clock()
                    self.decisions[key] = reject
                    self.s['cert_geometry_calls'] += 1
                if reject:
                    self.s['cert_pruned'] += 1
                    return True
            return False
        finally:
            self.s['cert_s'] += perf_counter()-begin


class Arc(CachedCheck, CurveCBS):
    def state_layers(self, i, b, T):
        return self.layers(i,b,T)[0]


class Line(CachedCheck, GroupSplitCBS):
    def state_layers(self, i, b, T):
        key = (i,b)
        if key not in self.reach:
            self.reach[key] = tuple(map(tuple,self.id_layers(i,b,T)))
        return self.reach[key]


def setup(space, scene, n, three, group, deadline, epsilon=EPSILON):
    template, start, end = configuration(n, scene)
    line = space in ('line','line_common')
    lattice = build_lattice(BOUNDS,*SCENES[scene],SPACING,DT,RADIUS,polyline=line)
    starts = [lattice.node(*p,0) for p in start]
    goals = [lattice.node(*p,0 if line else 1) for p in end]
    if space == 'line':
        adj = tuple(np.array(sorted({lattice.primitives[p].end for p in moves} - {s}), dtype=int)
                    for s,moves in enumerate(lattice.outgoing))
        case = Case(scene,template,(lattice.nodes[:,:2],)*n,(adj,)*n,tuple(starts),tuple(goals),
                    np.array(SCENES[scene][0]),BOUNDS,RADIUS,epsilon,DT,{'boxes':SCENES[scene][1]})
        solver = Line(case,three,deadline,grouped=group,policy='skip')
    else:
        solver = Arc(lattice,template,starts,goals,epsilon,RADIUS,deadline,grouped=group)
    solver.use_three = three
    solver.cert_epsilon = epsilon + 1e-9
    solver.by_horizon = []
    if three:
        solver.xy, inv = np.unique(lattice.nodes[:,:2], axis=0,return_inverse=True)
        solver.xy_index = inv.tolist()
        if solver.basis is None:
            solver.basis = certificate.prepare(template)
    return solver,lattice,starts,goals,template


def verify(space,lattice,path,starts,goals,template,T,epsilon):
    if space=='line':
        assert tuple(path[0])==tuple(starts) and tuple(path[-1])==tuple(goals)
        assert len(path)==T+1
        ids=[[next(p for p in lattice.outgoing[a] if lattice.primitives[p].end==b)
              for a,b in zip(route,route[1:])] for route in zip(*path)]
    else:
        ids=path
    checker=CurveChecker(template,epsilon+1e-9,RADIUS)
    states=starts
    for step in zip(*ids):
        motion=[lattice.primitives[p] for p in step]
        assert [m.start for m in motion]==states and checker.check(motion) is None
        states=[m.end for m in motion]
    assert all(len(route)==T for route in ids) and states==goals
    return ids


def run_query(job, methods=METHODS):
    out, budget, epsilon, space, scene, n, core, rotation = job
    os.sched_setaffinity(0,{core})
    rows=[]
    for three,group in methods[rotation:]+methods[:rotation]:
        method={(0,0):'baseline',(1,0):'three',(0,1):'group',(1,1):'full'}[three,group]
        start=perf_counter()
        solver,lat,starts,goals,template=setup(space,scene,n,three,group,start+budget,epsilon)
        built=perf_counter()
        status,path,T=solver.solve(None)
        elapsed=perf_counter()-start
        ids=None if path is None else verify(space,lat,path,starts,goals,template,T,epsilon)
        row=dict(space=space,scene=scene,n=n,method=method,status=status,T=T,elapsed=elapsed,
                 setup_s=built-start,budget=budget,core=core,
                 **{k:solver.s[k] for k in ('ct_popped','ct_expanded','ct_generated','replans',
                                            'cert_calls','cert_pruned','cert_s','cert_cache_hits','cert_geometry_calls')})
        dest=out/f'{space}_{scene}_{n}_{method}.json'
        dest.write_text(json.dumps(dict(**row,counters=dict(solver.s),horizons=solver.by_horizon,
                                       paths=ids,template=template.tolist(),starts=starts,goals=goals,
                                       bounds=BOUNDS,obstacles=SCENES[scene],epsilon=epsilon,spacing=SPACING,
                                       radius=RADIUS,dt=DT),indent=2)+'\n')
        print(space,scene,n,method,status,T,round(elapsed,3),row['cert_pruned'],flush=True)
        rows.append(row)
    return rows


def physical_cores():
    groups={}
    for cpu in sorted(os.sched_getaffinity(0)):
        path=Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        group=(path/'thread_siblings_list').read_text().strip()
        groups.setdefault(group,cpu)
    return list(groups.values())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('results/cbs_space_ablation'))
    p.add_argument('--budget',type=float,default=20.)
    p.add_argument('--confirm', action='store_true', help='repeat three highlighted on/off pairs in alternating order')
    p.add_argument('--epsilon',type=float,default=EPSILON)
    p.add_argument('--jobs',type=int,default=4)
    args=p.parse_args()
    cores=physical_cores()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.confirm:
        for ri in range(3):
            for space,scene,n,epsilon in [('line','staggered',6,.23),('line','staggered',6,.10),
                                         ('arc','gaps',8,.23)]:
                dest=args.out/f'repeat{ri+1}_eps{epsilon}'
                dest.mkdir(exist_ok=True)
                run_query((dest,args.budget,epsilon,space,scene,n,cores[0],ri%2),[(False,True),(True,True)])
        return
    specs=list(product(('line','arc'),SCENES,(4,6,8)))
    # Each worker owns one distinct physical core and processes whole matched blocks.
    jobs=[(args.out,args.budget,args.epsilon,*s,cores[i%args.jobs],i%4) for i,s in enumerate(specs)]
    blocks=[jobs[i::args.jobs] for i in range(args.jobs)]
    with ProcessPoolExecutor(len(blocks)) as pool:
        rows=[r for block in pool.map(run_block,blocks) for r in block]
    with (args.out/'runs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def run_block(block):
    return [row for job in block for row in run_query(job)]


if __name__=='__main__':
    main()
