"""Apply only affine ASYM to archived, witness-feasible 2025 CBS children."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from formation.bary_prune.affine_asym import AffineAsymCBS
from scripts.experiments.formation_cbs_cases import LINE_RADIUS, line_lattice, node_ids


def replay(solver, event):
    paths = tuple(tuple(p) for p in event['parent_paths'])
    constraints = tuple(frozenset(map(tuple, side)) for side in event['parent_constraints'])
    step, bound, i = (event[key] for key in ('step','bound','agent'))
    conflict = solver._check(tuple(p[step-1] for p in paths))
    if (conflict.kind != 'affine' or len(conflict.agents) != 4 or
        conflict.time != event['local_time'] or
        not np.allclose(np.outer(conflict.weights, conflict.direction),
                        np.outer(event['weights'], event['direction']))):
        raise ValueError('archived four-member witness does not match the current conflict')
    bans = dict(solver._affine_split(constraints, paths, bound, step, conflict))[i]
    child = constraints[i] | bans
    common_witness = all((k,-1,a) not in child for k,a in enumerate(event['witness'][i],1))
    old = event['group']['projection_repeated']
    row = dict(step=step,bound=bound,agent=i,role='fourth' if i==conflict.agents[3] else 'anchor',
               common_witness=common_witness,asym_bans=len(bans),group_bans=event['group_count'],
               group_repeat=old,asym_repeat=None,source=None)
    if not common_witness:
        return row
    for key in ('single','group'):
        if child == constraints[i] | frozenset(map(tuple,event[key+'_bans'])):
            row.update(asym_repeat=event[key]['projection_repeated'],source='archived_'+key)
            return row
    new = solver._replan(i,child,bound,paths)
    if new is None:
        raise RuntimeError('known feasible witness was lost during replanning')
    routes = solver._pad(paths[:i]+(new,)+paths[i+1:],max(bound,len(new)))
    xy = np.array([solver.lattice.primitives[p[step-1]].pose(conflict.time)[:2] for p in routes])
    projection = float(conflict.weights @ (xy-xy[0]) @ conflict.direction)
    row.update(asym_repeat=projection>event['threshold_m'],source='asym_replan')
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,default=Path('results/formation_cbs_comparison'))
    parser.add_argument('--out',type=Path,default=Path('results/formation_cbs_asym'))
    args=parser.parse_args()
    cases={c['id']:c for c in json.loads((args.baseline/'cases.json').read_text())}
    rows=[]
    for eps,tag in ((.1,'e010'),(.23,'e023')):
        for line in (args.baseline/f'paired_parent_{tag}.jsonl').read_text().splitlines():
            d=json.loads(line)
            if d['family']!='2025' or not d.get('events'):
                continue
            c=cases[d['case_id']]
            lat=line_lattice(c)
            starts, goals=(node_ids(lat,c[key],True) for key in ('starts','goals'))
            for method in ('asym_action','asym_vertex'):
                solver=AffineAsymCBS(lat,c['template'],starts,goals,eps,LINE_RADIUS,float('inf'),
                                     anchor_vertices=method=='asym_vertex')
                for idx,event in enumerate(d['events']):
                    rows.append(dict(epsilon=eps,method=method,case_id=c['id'],map_id=c['map_id'],
                                     event=idx,**replay(solver,event)))
    with (args.out/'replay.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader();w.writerows(rows)
    for eps in (.10,.23):
        for method in ('asym_action','asym_vertex'):
            for role in ('all','anchor','fourth'):
                selected=[r for r in rows if r['epsilon']==eps and r['method']==method and (role=='all' or r['role']==role)]
                paired=[r for r in selected if r['common_witness']]
                print(eps,method,role,'paired/available',len(paired),len(selected),'asym / D repeat',
                      sum(r['asym_repeat'] for r in paired),sum(r['group_repeat'] for r in paired),
                      'only ASYM / only D',sum(r['asym_repeat'] and not r['group_repeat'] for r in paired),
                      sum(r['group_repeat'] and not r['asym_repeat'] for r in paired),dict(Counter(r['source'] for r in paired)))


if __name__=='__main__':
    main()
