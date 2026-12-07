"""Incrementally audit returned formation paths; never invoke a planner.

Run with: taskset -c 15 nice -n 19 python -m scripts.diagnostics.audit_returned_formation_paths
Each successful raw result gets an audit JSON of the same name. Identical paths
on the same case and space reuse one audit. Failed solves are left untouched.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from formation.bary_prune.ack_model import Vehicle, build_ack_lattice, case_nodes, trajectory_metrics
from scripts.diagnostics.audit_formation_comparison import audit_line
from scripts.experiments.formation_cbs_cases import DEFAULT_OUT, LINE_RADIUS, line_lattice, node_ids


def arrival_times(lat, starts, goals, paths, dt):
    """First time after which the agent remains at its goal, including padding."""
    arrivals=[]
    for start,goal,route in zip(starts,goals,paths):
        states=[int(start)]
        for pid in route:
            states.append(lat.primitives[pid].end)
        if states[-1]!=goal:
            return None
        last_outside=max((t for t,state in enumerate(states) if state!=goal),default=-1)
        arrivals.append((last_outside+1)*dt)
    return arrivals


def line_metrics(case, lat, paths):
    starts=node_ids(lat,case['starts'],True)
    goals=node_ids(lat,case['goals'],True)
    out=audit_line(lat,case['template'],starts,goals,paths,LINE_RADIUS,case)
    upper=out['affine_max_m']; lower=max(0.,upper-out['affine_optimality_gap_m']-1e-9)
    upper+=1e-9
    def threshold(e):
        if upper<=e:
            return True
        if lower>e:
            return False
        return None
    n=len(paths); T=max(map(len,paths)); xy=np.empty((T+1,n,2))
    for i,(start,route) in enumerate(zip(starts,paths)):
        xy[0,i]=lat.nodes[start,:2]
        for t,pid in enumerate(route,1):
            xy[t,i]=lat.nodes[lat.primitives[pid].end,:2]
        xy[len(route)+1:,i]=xy[len(route),i]
    template=np.asarray(case['template'],dtype=float)
    delta=xy[:,:,None,:]-xy[:,None,:,:]-(template[None,:,None,:]-template[None,None,:,:])
    out.update(pass_e010=threshold(.10),pass_e023=threshold(.23),
               affine_max_lower=lower,affine_max_upper=upper,
               ad_layer_mean_rad=None,cd_layer_mean_m=float(np.linalg.norm(delta,axis=3).sum(axis=(1,2)).mean()/(n*n)),
               ad_sample_mean_rad=None,cd_sample_mean_m=None)
    return out, starts, goals


def audit(case, space, paths, lat, timeout):
    t0=perf_counter()
    if space=='line':
        metrics,starts,goals=line_metrics(case,lat,paths)
        dt=1.
    elif space=='ack':
        starts=case_nodes(lat,case['starts']); goals=case_nodes(lat,case['goals'])
        dt=Vehicle().duration
        try:
            metrics=trajectory_metrics(case,lat,paths,deadline=t0+timeout)
        except TimeoutError:
            metrics={'safe':None,'reason':'audit_timeout','pass_e010':None,'pass_e023':None}
    else:
        raise ValueError(f'unknown space {space!r}')
    T=max(map(len,paths))
    arrivals=arrival_times(lat,starts,goals,paths,dt)
    metrics.update(makespan_steps=T,duration_s=T*dt,
                   permanent_arrival_times_s=arrivals,
                   mean_permanent_arrival_s=None if arrivals is None else float(np.mean(arrivals)),
                   audit_elapsed_s=perf_counter()-t0)
    return metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=DEFAULT_OUT)
    p.add_argument('--timeout',type=float,default=120.,help='seconds per Ackermann path audit')
    p.add_argument('--space',choices=('line','ack'))
    args=p.parse_args()
    cases={case['id']:case for case in json.loads((args.root/'cases.json').read_text())}
    destdir=args.root/'audit'; destdir.mkdir(parents=True,exist_ok=True)
    cache={}; lattices={}
    for file in sorted((args.root/'raw').glob('*.json')):
        result=json.loads(file.read_text())
        if result.get('status')!='success' or result.get('paths') is None:
            continue
        space=result['space']
        if args.space and args.space!=space:
            continue
        dest=destdir/file.name
        path_key=(result['id'],space,json.dumps(result['paths'],separators=(',',':')))
        if dest.exists():
            saved=json.loads(dest.read_text())
            cache[path_key]=saved['metrics']
            continue
        if path_key not in cache:
            case=cases[result['id']]
            lattice_key=(case['map_id'],space)
            if lattice_key not in lattices:
                lattices[lattice_key]=line_lattice(case) if space=='line' else build_ack_lattice(case)
            cache[path_key]=audit(case,space,result['paths'],lattices[lattice_key],args.timeout)
        row={'id':result['id'],'space':space,'method':result['method'],
             'epsilon':result['epsilon'],'source_status':result['status'],
             'reported_T':result['T'],'metrics':cache[path_key]}
        tmp=dest.with_suffix('.tmp'); tmp.write_text(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n'); tmp.replace(dest)
        print(dest.name,'safe=',row['metrics']['safe'],'e010=',row['metrics'].get('pass_e010'),
              'e023=',row['metrics'].get('pass_e023'),flush=True)


if __name__=='__main__':
    main()
