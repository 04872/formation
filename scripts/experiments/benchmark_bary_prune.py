"""From-scratch matched time-to-solution and fixed-horizon diagnostics."""
import argparse
import csv
import json
import os
import platform
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from formation.bary_prune.cases import constructed_case, random_case
from formation.bary_prune.search import solve
from scripts.diagnostics.audit_bary_prune import check_solution


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('results/bary_prune'))
    parser.add_argument('--timeout',type=float,default=1.)
    parser.add_argument('--seeds',type=int,default=8)
    parser.add_argument('--repeats',type=int,default=2)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if hasattr(os,'sched_getaffinity'):
        os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    settings=dict(timeout=args.timeout,seeds=args.seeds,repeats=args.repeats,
                  cpu=sorted(os.sched_getaffinity(0)),platform=platform.platform(),
                  python=platform.python_version(),numpy=np.__version__,branch_stride=3,
                  modes=['incremental','tight_LB','loose_LB_plus_2'])
    (args.output/'settings.json').write_text(json.dumps(settings,indent=2))
    plan=[('constructed',n,0,0,.05) for n in (4,5,6,8,10)]
    plan.extend(('forest',n,d,s,e) for n,d,s,e in product((4,5),(5,14),range(args.seeds),(.05,.30)))
    trial_modes={'incremental':None,'tight_LB':('lb_plus',0),'loose_LB_plus_2':('lb_plus',2)}
    values=[]
    verified={}
    rng=np.random.default_rng(2221)
    with (args.output/'runs.jsonl').open('w',buffering=1) as raw:
        for rep in range(args.repeats):
            for index in rng.permutation(len(plan)):
                family,n,density,seed,eps=plan[index]
                for mi,(mode,bound) in enumerate(trial_modes.items()):
                    outcomes=[]
                    for flip in (0,1):
                        on=bool((int(index)+mi+rep+flip)%2)
                        t0=perf_counter()
                        case=(constructed_case(n=n) if family=='constructed' else
                              random_case(n=n,density=density,seed=seed))
                        built=perf_counter()
                        stats={}
                        outcome=solve(case,eps,on,t0+args.timeout,stats=stats,fixed_T=bound)
                        elapsed=perf_counter()-t0
                        rec=dict(family=family,n=n,density=density,seed=seed,epsilon=eps,mode=mode,
                                 repeat=rep,enabled=int(on),status=outcome['status'],lb=outcome['lower_bound'],
                                 makespan=outcome['makespan'],wall_s=elapsed,build_s=built-t0,**stats)
                        values.append(rec)
                        path=outcome['path']
                        audit=None
                        if path is not None:
                            key=(family,n,density,seed,eps,tuple(path))
                            if key not in verified:
                                verified[key]=check_solution(case,path,eps)
                            audit=verified[key]
                        raw.write(json.dumps(dict(**rec,path=path,horizons=outcome['horizons'],audit=audit))+'\n')
                        outcomes.append(outcome)
                    a,b=outcomes
                    resolved={'success','no_single_robot_path','infeasible','infeasible_at_T'}
                    if a['status'] in resolved and b['status'] in resolved:
                        if (a['status'],a['makespan'])!=(b['status'],b['makespan']):
                            raise ValueError(('mismatched solutions',case.name,mode,outcomes))
    with (args.output/'runs.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=values[0])
        writer.writeheader()
        writer.writerows(values)
    print('runs',len(values),'distinct validated solutions',len(verified),flush=True)


if __name__=='__main__':
    main()
