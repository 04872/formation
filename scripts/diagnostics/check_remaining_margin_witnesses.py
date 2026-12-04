"""Replay the feasible CT parents where weakening the original bans was studied."""
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path
from time import perf_counter

from formation.bary_prune.group_split import GroupSplitCBS
from scripts.diagnostics.audit_adaptive_branch_conflicts import preserves
from scripts.experiments.benchmark_affine_window import make_case


def key(rec):
    return tuple(rec[f] for f in ('family', 'n', 'density', 'epsilon', 'seed'))


def replay(case, previous, witness):
    T = len(witness) - 1
    capture = []
    planner = GroupSplitCBS(case, True, perf_counter()+120, policy='skip', split_observer=capture.append)
    planner.paths, planner.reach, planner.reach_ids = {}, {}, {}
    constraints = [frozenset() for _ in case.points]
    paths = [planner.plan(i,c,T) for i,c in enumerate(constraints)]
    totals, out = Counter(), []
    for_search = iter(previous['events'])
    while (conflict := planner.conflict(paths)) is not None:
        k, split = conflict
        capture.clear()
        children = planner.split_bans(constraints,paths,T,k,split)
        if capture:
            rec = capture[0]
            prior = next(for_search)
            assert k == prior['k'] and list(rec['agents']) == prior['support']
            floor, costs, steps = [], {}, []
            for (i, bans), ids, scores in zip(rec['bans']['original'], rec['vertices'], rec['scores']):
                inside = [Fraction(float(s)) for v,s in zip(ids,scores) if (k,-1,int(v)) in bans]
                outside = [Fraction(float(s)) for v,s in zip(ids,scores) if (k,-1,int(v)) not in bans]
                low = min(inside)
                floor.append(low)
                if outside:
                    costs[i] = low-min(outside)
                    steps.append(low-max(outside))
            margin = sum(floor)-Fraction(float(rec['threshold']))
            assert margin > 0
            removable = [int(i) for i,c in costs.items() if c < margin]
            totals['certificates'] += 1
            totals['removable_members'] += len(removable)
            totals['admissible_next_steps'] += sum(c < margin for c in steps)
            totals['previously_reduced_parents'] += prior['reduced_effective']
            returns = 0
            for pair in prior['pairs']:
                if not pair.get('returns_original_box'):
                    continue
                i = pair['agent']
                bans = dict(children)[i]
                path = planner.plan(i, constraints[i] | bans, T)
                assert i not in removable and path is not None
                returns += int((k,-1,path[k]) in bans)
                totals['previously_returned_to_box'] += 1
            totals['new_returns_on_those_pairs'] += returns
            out.append(dict(k=k, slack=float(margin), smallest_next_cost=float(min(steps)) if steps else None,
                            smallest_full_cost=float(min(costs.values())) if costs else None, removable=removable))
        for i,bans in children:
            if preserves(witness,i,bans):
                constraints[i] |= bans
                paths[i] = planner.plan(i,constraints[i],T)
                break
        else:
            raise AssertionError('lost witness')
    assert next(for_search,None) is None
    return totals, out


def main():
    root=Path('results')
    paired=root/'affine_window_cbs/paired'
    old=root/'affine_adaptive_split'
    output={}
    for group, file, sources in [('original', 'branch_conflicts.json', [paired/'runs.jsonl',paired/'connected_forests.jsonl']),
                                  ('holdout', 'holdout_branch_conflicts.json', [old/'pilot/runs.jsonl'])]:
        paths={}
        for source in sources:
            for line in source.open():
                r=json.loads(line)
                if r.get('status')=='success' and (r.get('mode')=='incremental' if group=='original' else r.get('dataset')=='holdout') and r['family']!='pentagon':
                    paths.setdefault((key(r),r['variant']), r['path'])
        total, cases=Counter(), []
        for previous in json.loads((old/file).read_text())['cases']:
            spec={k:previous[k] for k in ('family','n','density','seed','epsilon')}
            counts, events=replay(make_case(spec),previous,paths[key(previous),'triangle' if group == 'original' else previous['witness_variant']])
            total.update(counts)
            cases.append(dict(**spec, events=events))
        output[group]=dict(totals=dict(total),cases=cases)
    dest=root/'affine_remaining_margin/witnesses.json'
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(output,indent=2))
    print({k:r['totals'] for k,r in output.items()})


if __name__=='__main__':
    main()
