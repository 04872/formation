"""Run matched external formation planners and the A–D affine split experiment."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from collections import deque
from itertools import product
import json
import os
from pathlib import Path
from time import perf_counter

from formation.bary_prune.ebc_cbs import EBCCBS
from formation.bary_prune.maif20 import solve_maif
from formation.bary_prune.search import NumericalAmbiguity
from .benchmark_cbs_space_ablation import physical_cores
from .formation_cbs_cases import DEFAULT_OUT, LINE_RADIUS, line_lattice, node_ids

TOLERANCES = (.10,.23)
NATIVE = ('native20','swarm20','scmp')


ASYM = ('asym_action', 'asym_vertex')


def specs(space, *, include_asym=False):
    native = ('native20','swarm20') if space == 'line' else ('scmp',)
    hard = ('A','B','C','D','full') if space == 'line' else ('full',)
    if include_asym and space == 'line':
        hard += ASYM + ('D_dual',)
    if include_asym:
        hard += ('full_dual',)
    return [(m,None) for m in native] + list(product(hard,TOLERANCES))


def tag(eps):
    return 'native' if eps is None else f'e{round(eps*100):03d}'


def run(case,space,method,epsilon,lat,setup,budget):
    from formation.bary_prune.ack_model import Vehicle, case_nodes, solve_ours
    from formation.bary_prune.scmp import solve_scmp
    t0 = perf_counter()
    deadline = t0 + budget - setup
    paths, T, stats = None, None, {}
    try:
        if space=='line':
            ss,gg = [node_ids(lat,case[key],True) for key in ('starts','goals')]
            if method in ('native20','swarm20','A','B'):
                status,paths,T,stats=solve_maif(method,lat,case['template'],ss,gg,epsilon or .10,
                                                LINE_RADIUS,deadline)
            elif method in ASYM:
                from formation.bary_prune.affine_asym import AffineAsymCBS
                solver=AffineAsymCBS(lat,case['template'],ss,gg,epsilon,LINE_RADIUS,deadline,
                                     anchor_vertices=method=='asym_vertex')
                status,paths,T=solver.solve()
                stats=solver.s
            else:
                solver=EBCCBS(lat,case['template'],ss,gg,epsilon,LINE_RADIUS,deadline,
                              polyline=True,three=method in ('full','full_dual'),grouped=method!='C',
                              affine_mc=False,point_dual=method in ('D_dual','full_dual'))
                status,paths,T=solver.solve()
                stats=solver.s
        elif method=='scmp':
            ss,gg = [case_nodes(lat,case[key]) for key in ('starts','goals')]
            status,paths,T,stats=solve_scmp(lat,case['template'],ss,gg,deadline)
        else:
            res=solve_ours(case,epsilon,deadline,lattice=lat,point_dual=method=='full_dual')
            status,paths,T,stats=res['status'],res['trajectories'],res['makespan'],res['metrics']
    except NumericalAmbiguity as exc:
        status,stats='numerically_unresolved',{'reason':str(exc)}
    except TimeoutError:
        status='timeout'
    elapsed = perf_counter()-t0+setup
    # Assignment includes one physical map build per run. Certificate verification
    # and writing results are offline and identical for each space's methods.
    return dict(id=case['id'],map_id=case['map_id'],density=case['density'],n=case['n'],
                family=case['family'],space=space,method=method,epsilon=epsilon,budget=budget,
                status=status,paths=paths,T=T,duration_s=None if T is None else
                T*(1. if space=='line' else Vehicle().duration),elapsed=elapsed,
                setup_s=setup,counters=dict(stats))


def task(block):
    from formation.bary_prune.ack_model import build_ack_lattice
    out,space,variants,budget,core,rows = block
    os.sched_setaffinity(0,{core})
    last_map, lat, setup = None, None, None
    for index, case in rows:
        shift=index%len(variants)
        for method,eps in variants[shift:]+variants[:shift]:
            dest=out/'raw'/f"{case['id']}__{space}__{method}__{tag(eps)}.json"
            if dest.exists():
                continue
            if last_map!=case['map_id']:
                begin=perf_counter()
                lat=line_lattice(case) if space=='line' else build_ack_lattice(case)
                setup=perf_counter()-begin
                last_map=case['map_id']
            row=run(case,space,method,eps,lat,setup,budget)
            row['core']=core
            tmp=dest.with_suffix('.tmp')
            tmp.write_text(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            tmp.replace(dest)
            print(dest.stem,row['status'],row['T'],round(row['elapsed'],3),flush=True)


def run_limited(jobs, max_active):
    # One case per dispatch so a difficult lane does not leave other cores idle.
    # A lane owns one physical core and never has two simultaneous cases.
    queues = {}
    for out, space, variants, budget, core, rows in jobs:
        todo = deque((i,c) for i,c in rows if any(
            not (out/'raw'/f"{c['id']}__{space}__{m}__{tag(e)}.json").exists() for m,e in variants))
        queues[core] = ((out,space,variants,budget,core),todo)
    running = {}
    with ProcessPoolExecutor(max_active) as pool:
        while True:
            idle = [core for core,(_,q) in queues.items() if q and core not in running.values()]
            for core in sorted(idle,key=lambda c:len(queues[c][1]),reverse=True)[:max_active-len(running)]:
                args,q = queues[core]
                result = pool.submit(task,(*args,[q.popleft()]))
                running[result]=core
            if not running:
                return
            finished,_ = wait(running,return_when=FIRST_COMPLETED)
            for future in finished:
                future.result()
                del running[future]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DEFAULT_OUT)
    p.add_argument('--space',choices=['line','ack'],required=True)
    p.add_argument('--methods',nargs='+')
    p.add_argument('--budget',type=float,default=90.)
    p.add_argument('--jobs',type=int,default=12)
    p.add_argument('--max-active',type=int,help='maximum concurrent CPU lanes; keeps each case on its assigned core')
    p.add_argument('--core-offset',type=int,default=0)
    p.add_argument('--maps',nargs='+')
    p.add_argument('--case-ids', nargs='+')
    p.add_argument('--epsilon', type=float, choices=TOLERANCES)
    args=p.parse_args()
    cases=json.loads((args.out/'cases.json').read_text())
    (args.out/'raw').mkdir(exist_ok=True)
    cores=physical_cores()[args.core_offset:args.core_offset+args.jobs]
    rows=[(i,c) for i,c in enumerate(cases) if (args.maps is None or c['map_id'] in args.maps)
          and (args.case_ids is None or c['id'] in args.case_ids)]
    methods=args.methods or [s[0] for s in specs(args.space)]
    if set(methods) - {m for m,_ in specs(args.space, include_asym=True)}:
        p.error('unsupported method for this motion space')
    variants=[(m,e) for m,e in specs(args.space, include_asym=True) if m in methods
              and (e is None or args.epsilon is None or e==args.epsilon)]
    jobs=[(args.out,args.space,variants,args.budget,core,rows[j::len(cores)])
          for j,core in enumerate(cores)]
    if args.max_active is not None:
        run_limited(jobs, min(args.max_active, len(jobs)))
        return
    with ProcessPoolExecutor(len(jobs)) as pool:
        list(pool.map(task,jobs))


if __name__=='__main__':
    main()
