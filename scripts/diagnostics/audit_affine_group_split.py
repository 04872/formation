"""Measure repeated affine conflicts along CT branches that retain a known solution.

The known path is used only by this diagnostic. The ordinary paired planning runs
never receive it. Each step follows the first child that preserves this witness.
"""
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from formation.bary_prune.cases import Case
from formation.bary_prune.group_split import GroupSplitCBS
from scripts.diagnostics.audit_bary_prune import check_solution
from scripts.experiments.benchmark_affine_window import make_case


OUT = Path('results/affine_group_split')


def feasible_case(n, bad_choices):
    theta = np.arange(n) * (2 * np.pi / n)
    template = 20 * np.column_stack((np.cos(theta), np.sin(theta)))
    points, neighbors = [], []
    for i, r in enumerate(template):
        mid = [[1, h] for h in np.linspace(0.8, 1.2, bad_choices)] if i == 3 else []
        # The legal middle position is last in the same single-robot tie order.
        vertices = np.array([[0, 0], [2, 0], *mid, [1, 0]]) + r
        middle = tuple(range(2, len(vertices)))
        graph = (middle, middle) + ((0, 1),) * len(middle)
        points.append(vertices)
        neighbors.append(graph)
    return Case('feasible_fan', template, tuple(points), tuple(neighbors), (0,) * n,
                (1,) * n, np.empty((0, 3)), (-22, 24, -22, 22), 0.05, 0.001, 1, {})


def trace(case, witness, grouped):
    T = len(witness) - 1
    planner = GroupSplitCBS(case, True, perf_counter() + 120, grouped=grouped)
    planner.paths, planner.reach, planner.reach_ids = {}, {}, {}
    constraints = [frozenset() for _ in range(case.n)]
    paths = [planner.plan(i, constraints[i], T) for i in range(case.n)]
    events = []
    while (conflict := planner.conflict(paths)) is not None:
        k, split = conflict
        # Every recorded node admits the audited witness, so a sound whole-node
        # rejection can never fire. Run the same three-point check to verify.
        if planner.rejected(constraints, T, k):
            raise AssertionError('pruned a node that contains the feasible path')
        branch = planner.split_bans(constraints, paths, T, k, split)
        affine = all(ban[1] == -1 for _, ban in split)
        support = [i for i, _ in split]
        event = dict(k=k, affine=affine, support=support, sizes=[len(b) for _, b in branch])
        box = None
        if affine:
            if grouped:
                box = branch
            else:
                # Shadow computation for attribution only. It changes no bans.
                planner.grouped = True
                box = planner.split_bans(constraints, paths, T, k, split)
                planner.grouped = False
        for i, bans in branch:
            if any(witness[h][i] == v and (u == -1 or witness[h-1][i] == u)
                   for h, u, v in bans):
                continue
            event['chosen_agent'] = i
            constraints[i] |= bans
            paths[i] = planner.plan(i, constraints[i], T)
            if paths[i] is None:
                raise AssertionError('lost single-agent witness')
            break
        else:
            raise AssertionError('no child retains the witness')
        if box is not None:
            event['child_repeats_box'] = all((k, -1, paths[j][k]) in banned
                                             for j, banned in box)
        events.append(event)
    check_solution(case, list(zip(*paths)), case.epsilon)
    repeats = sum(a['affine'] and b['affine'] and (a['k'], a['support']) == (b['k'], b['support'])
                  for a,b in zip(events, events[1:]))
    return dict(steps=len(events), affine=sum(e['affine'] for e in events), repeats=repeats,
                box_repeats=sum(e.get('child_repeats_box', False) for e in events),
                grouped=sum(e['affine'] and max(e['sizes']) > 1 for e in events), events=events)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for n in (4, 5, 8):
        for m in (4, 16, 64):
            case = feasible_case(n, m)
            for grouped in (False, True):
                start = perf_counter()
                solver = GroupSplitCBS(case, True, start+60, grouped=grouped)
                status, path, T = solver.solve(None)
                elapsed = perf_counter() - start
                assert status == 'success' and T == 2
                audit = check_solution(case, path, case.epsilon)
                records.append(dict(n=n, m=m, grouped=grouped, T=T, seconds=elapsed,
                                    stats=dict(solver.s), audit=audit, path=path))
    (OUT/'feasible_fan.json').write_text(json.dumps(records, indent=2))
    # A fixed, previously audited path for each map is shared by both traces.
    paired = Path('results/affine_window_cbs/paired')
    seen, traces = set(), []
    for filename in ('runs.jsonl','connected_forests.jsonl'):
        for line in (paired/filename).read_text().splitlines():
            r = json.loads(line)
            if r.get('variant') != 'triangle' or r.get('status') != 'success' or r.get('mode') != 'incremental' or r['family']=='pentagon':
                continue
            spec = {key:r[key] for key in ('family','n','density','seed','epsilon')}
            key = tuple(spec.values())
            if key in seen:
                continue
            seen.add(key)
            case = make_case(spec)
            check_solution(case, r['path'], case.epsilon)
            traces.append(dict(**spec, T=len(r['path'])-1, point=trace(case,r['path'],False),
                               group=trace(case,r['path'],True)))
    (OUT/'witness_traces.json').write_text(json.dumps(traces, indent=2))


if __name__ == '__main__':
    main()
