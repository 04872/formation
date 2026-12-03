"""Longer paired searches on every incrementally censored condition of the primary sweep."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import argparse
import json
import os
from formation.bary_prune.cases import constructed_case, random_case
from formation.bary_prune.search import solve
from scripts.diagnostics.audit_bary_prune import check_solution


def batch(work):
    cpu,entries,budget=work
    os.sched_setaffinity(0,{cpu})
    records=[]
    for index,(family,n,density,seed,eps) in entries:
        for j in range(2):
            on=(index+j)%2
            t0=perf_counter()
            case=constructed_case(n=n) if family=='constructed' else random_case(n=n,density=density,seed=seed)
            out=solve(case,eps,on,t0+budget)
            wall=perf_counter()-t0
            rec=dict(family=family,n=n,density=density,seed=seed,epsilon=eps,enabled=on,
                     budget=budget,cpu=cpu,wall_s=wall,**out)
            if out['path']:
                rec['audit']=check_solution(case,out['path'],eps)
            records.append(rec)
    return records


def main(directory,budget):
    rows=[json.loads(l) for l in (directory/'runs.jsonl').read_text().splitlines()]
    conditions=sorted({(r['family'],r['n'],r['density'],r['seed'],r['epsilon']) for r in rows
                       if r['mode']=='incremental' and r['status']=='timeout'})
    cpus=[]
    seen=set()
    for cpu in sorted(os.sched_getaffinity(0)):
        siblings=Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list').read_text()
        if siblings not in seen:
            cpus.append(cpu)
            seen.add(siblings)
        if len(cpus)==4: break
    entries=list(enumerate(conditions))
    with ProcessPoolExecutor(len(cpus)) as pool, (directory/'extended.jsonl').open('w',buffering=1) as out:
        for records in pool.map(batch,[(c,entries[i::len(cpus)],budget) for i,c in enumerate(cpus)]):
            for rec in records:
                out.write(json.dumps(rec)+'\n')
    print('extended pairs',len(conditions),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--directory',type=Path,default=Path('results/bary_prune'))
    ap.add_argument('--timeout',type=float,default=8.)
    ap.add_argument('--ten-only',action='store_true',help='Only rerun the ten-robot growth case')
    args=ap.parse_args()
    if args.ten_only:
        rows=batch((min(os.sched_getaffinity(0)),[(0,('constructed',10,0,0,.05))],args.timeout))
        (args.directory/'constructed_10_long.json').write_text(json.dumps(rows,indent=2))
    else:
        main(args.directory,args.timeout)
