"""Capture fixed CT prefixes, then replay the three-point check on identical nodes."""
import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter as clock
from unittest.mock import patch

import numpy as np

from formation.bary_prune import certificate, curve_cbs
from formation.bary_prune.curve_cbs import CurveCBS
from scripts.experiments.benchmark_curve_cbs import (
    BOUNDS, DT, RADIUS, SCENES, SPACING, build_lattice, configuration,
)

# Fixed stopping horizons from the 20 s runs and two solved controls.
CASES = [('gaps', 8, 'point', 9), ('staggered', 6, 'group', 11),
         ('staggered', 8, 'group', 10), ('shear', 8, 'group', 11),
         ('gaps', 8, 'group', 9), ('shear', 6, 'group', 10)]
MODES = ('original', 'dedup', 'reuse')


class MeasuredCBS(CurveCBS):
    def __init__(self, *args, **kwargs):
        self.timing = Counter()
        super().__init__(*args, **kwargs)

    def _distances(self, goal):
        begin = clock()
        result = super()._distances(goal)
        self.timing['goal_dist_s'] += clock() - begin
        return result

    def _forward_states(self, i, bans, T):
        begin = clock()
        result = super()._forward_states(i, bans, T)
        self.timing['forward_s'] += clock() - begin
        self.timing['misses'] += 1
        return result

    def _backward_layers(self, i, bans, T, forward):
        begin = clock()
        result = super()._backward_layers(i, bans, T, forward)
        self.timing['backward_s'] += clock() - begin
        return result


def capture(solver, T, count):
    # Extract the generating parent at the actual CT enqueue, after dedup and replan.
    class PrefixComplete(Exception):
        pass

    root = (frozenset(),) * len(solver.starts)
    parent = {root: -1}
    records = []
    push = curve_cbs.heappush
    rejected = solver.rejected
    current = -1

    def enqueue(queue, entry):
        if len(entry) == 4:  # low-level A* entries have length 5
            parent[entry[2]] = current
        return push(queue, entry)

    def record(constraints, horizon, first):
        nonlocal current
        current = len(records)
        result = rejected(constraints, horizon, first)
        records.append((parent.pop(constraints), constraints, first, result))
        if len(records) == count:
            raise PrefixComplete
        return result

    with patch.object(curve_cbs, 'heappush', enqueue), patch.object(solver, 'rejected', record):
        try:
            solver.horizon(T)
        except PrefixComplete:
            pass
    return records


def save_nodes(path, records, T):
    with gzip.open(path, 'wt') as f:
        for idx, (parent, bans, first, pruned) in enumerate(records):
            changes = []
            if parent >= 0:
                changes = [(i, sorted(b - old)) for i, (old, b) in
                           enumerate(zip(records[parent][1], bans)) if b != old]
                assert len(changes) == 1
            print(json.dumps(dict(id=idx, T=T, parent=parent, added=changes,
                                  first=first, pruned=pruned)), file=f)


def load_nodes(path, n, T):
    records = []
    with gzip.open(path, 'rt') as f:
        for line in f:
            row = json.loads(line)
            assert row['T'] == T and row['id'] == len(records)
            parent = row['parent']
            bans = list(records[parent][1]) if parent >= 0 else [frozenset()] * n
            for i, extra in row['added']:
                bans[i] = bans[i].union(map(tuple, extra))
            records.append((parent, tuple(bans), row['first'], row['pruned']))
    return records


def candidate_stats(solver, records, T, xy_id, out):
    solver._layers = {}
    all_signatures = []
    changes = Counter()
    sizes = Counter()
    with gzip.open(out/'layers.csv.gz', 'wt', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['node','layer','member','poses','positions','parent_removed',
                         'parent_added','previous_removed','previous_added'])
        for idx, (parent, bans, first, _) in enumerate(records):
            layers = [solver.layers(i, b, T)[0] for i, b in enumerate(bans)]
            signature = []
            for k in range(T+1):
                team = tuple(frozenset(xy_id[v] for v in row[k]) for row in layers)
                signature.append(team)
                for i, xy in enumerate(team):
                    p = len(layers[i][k])
                    sizes['all_pose'] += p
                    sizes['all_xy'] += len(xy)
                    sizes['rows'] += 1
                    if 0 < k < T:
                        sizes['inner_pose'] += p
                        sizes['inner_xy'] += len(xy)
                        sizes['inner_rows'] += 1
                    if k == first:
                        sizes['conflict_pose'] += p
                        sizes['conflict_xy'] += len(xy)
                        sizes['conflict_rows'] += 1
                    vals = []
                    for prefix, other in [('parent', parent), ('previous', idx-1)]:
                        if other < 0:
                            vals.extend(['',''])
                            continue
                        prev = all_signatures[other][k][i]
                        vals.extend([len(prev-xy),len(xy-prev)])
                        changes[prefix+'_rows'] += 1
                        changes[prefix+'_changed'] += int(xy != prev)
                        changes[prefix+'_union'] += len(xy | prev)
                        changes[prefix+'_diff'] += len(xy ^ prev)
                        if prefix == 'parent' and bans[i] != records[parent][1][i]:
                            changes['restricted_rows'] += 1
                            changes['restricted_changed'] += int(xy != prev)
                    writer.writerow([idx,k,i,p,len(xy),*vals])
                for label, other in [('parent', parent), ('previous',idx-1)]:
                    if other >= 0:
                        changes[label+'_team_layers'] += 1
                        changes[label+'_team_changed'] += int(team != all_signatures[other][k])
            all_signatures.append(signature)
    return dict(sizes=sizes, changes=changes)


def replay(solver, records, T, mode, coords, xy_id, details=None):
    solver.timing.clear()
    solver._layers = {}
    # All caches start empty and are scoped to this map, team, and horizon.
    canonical = {}
    position_arrays = {}
    decisions = {}
    totals = Counter()
    begin = clock()
    for idx, (_, bans, first, expected) in enumerate(records):
        rows = [solver.layers(i,b,T)[0] for i,b in enumerate(bans)]
        for k in [first] + [j for j in range(T+1) if j != first]:
            start = clock()
            poses = [row[k] for row in rows]
            key = None
            hit = False
            if mode == 'original':
                points = [solver.lattice.nodes[list(ids),:2] for ids in poses]
            else:
                parts = []
                for ids in poses:
                    if ids not in canonical:
                        canonical[ids] = tuple(sorted({xy_id[v] for v in ids}))
                    parts.append(canonical[ids])
                key = (k, tuple(parts))
                hit = mode == 'reuse' and key in decisions
                if not hit:
                    points = []
                    for part in parts:
                        if part not in position_arrays:
                            position_arrays[part] = coords[list(part)]
                        points.append(position_arrays[part])
            totals['prepare_s'] += clock()-start
            totals['layer_visits'] += 1
            if hit:
                totals['hits'] += 1
                reject = decisions[key]
            else:
                batch_sizes = []
                start = clock()
                reject = certificate.rejected(solver.basis, points, solver.epsilon,
                                              deadline=solver.deadline,
                                              on_batch=batch_sizes.append if details is not None else None)
                elapsed = clock()-start
                totals['geometry_s'] += elapsed
                totals['geometry_calls'] += 1
                if mode == 'reuse':
                    decisions[key] = reject
                if details is not None:
                    cap = int(np.prod([len(points[b]) for b in solver.basis.indices]))
                    tested = sum(batch_sizes)
                    totals['possible_triples'] += cap
                    totals['actual_triples'] += tested
                    totals['batches'] += len(batch_sizes)
                    totals['one_batch_calls'] += int(len(batch_sizes)==1)
                    details.writerow([mode,idx,k,int(reject),cap,tested,len(batch_sizes)])
            if reject:
                break
        if reject != expected:
            raise AssertionError((idx, mode, expected, reject))
    totals['elapsed_s'] = clock()-begin
    totals.update(solver.timing)
    return totals


def case(args, scene, n, variant, T):
    dest = args.out / f'{scene}_{n}_{variant}_T{T}'
    dest.mkdir(parents=True,exist_ok=True)
    t = clock()
    lat = build_lattice(BOUNDS,*SCENES[scene],SPACING,DT,RADIUS)
    build = clock()-t
    template, xy, target = configuration(n, scene)
    solver = MeasuredCBS(lat,template,[lat.node(*p,0) for p in xy],
                         [lat.node(*p,1) for p in target], .23,RADIUS,float('inf'),variant=='group')
    goal_dist = solver.timing['goal_dist_s']
    nodefile = dest/'nodes.jsonl.gz'
    if not args.replay:
        save_nodes(nodefile,capture(solver,T,args.nodes),T)
    records = load_nodes(nodefile,n,T)
    t = clock()
    coords, inv = np.unique(lat.nodes[:,:2],axis=0,return_inverse=True)
    xy_id = inv.tolist()
    xy_index_s = clock()-t
    result = dict(scene=scene,n=n,T=T,variant=variant,nodes=len(records),
                  pruned=sum(row[3] for row in records),build_s=build,goal_dist_s=goal_dist,
                  xy_index_s=xy_index_s,states=len(lat.nodes),primitives=len(lat.primitives),
                  **candidate_stats(solver,records,T,xy_id,dest))
    with gzip.open(dest/'geometry.csv.gz','wt',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['mode','node','layer','rejected','possible_triples','actual_triples','batches'])
        counts = {m:replay(solver,records,T,m,coords,xy_id,writer) for m in MODES}
    repeats = {m:[] for m in MODES}
    for j in range(args.repeats):
        for mode in MODES[j%3:]+MODES[:j%3]:
            repeats[mode].append(replay(solver,records,T,mode,coords,xy_id))
    result['modes'] = {}
    for m, runs in repeats.items():
        result['modes'][m] = dict(counts=dict(counts[m]), timings={k:median(r[k] for r in runs)
                                   for k in runs[0]}, repeats=[r['elapsed_s'] for r in runs])
    print(scene,n,variant,T,len(records),flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('results/curve_certificate_profile'))
    p.add_argument('--nodes',type=int,default=1200)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--replay',action='store_true',help='reuse saved node lists')
    args = p.parse_args()
    data = [case(args,*spec) for spec in CASES]
    (args.out/'summary.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__ == '__main__':
    main()
