"""Extend the common time limit where paired final outcomes disagreed."""
import json
import os
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from scripts.experiments.benchmark_affine_window import make_case, physical_cpus
from scripts.diagnostics.audit_bary_prune import check_solution
from formation.bary_prune.group_split import GroupSplitCBS


def main():
    root = Path('results/affine_adaptive_split')
    rows = defaultdict(list)
    for line in (root/'final/runs.jsonl').read_text().splitlines():
        r = json.loads(line)
        k = tuple((field,r[field]) for field in ('family','n','density','epsilon','seed'))
        rows[k].append(r)
    cpu = physical_cpus()[-1]
    os.sched_setaffinity(0, {cpu})
    output=[]
    for k, group in rows.items():
        if {r['status'] for r in group} != {'success','timeout'}:
            continue
        spec = dict(k)
        timeout = 30
        for variant in ('original','skip','adaptive'):
            start=perf_counter()
            case=make_case(spec)
            planner=GroupSplitCBS(case, True, start+timeout, policy=variant)
            status,path,T=planner.solve(None)
            elapsed=perf_counter()-start
            output.append(dict(**spec,variant=variant,timeout_s=timeout,status=status,T=T,
                               seconds=elapsed,path=path,stats=dict(planner.s),
                               audit=check_solution(case,path,case.epsilon) if path else None))
    (root/'longer_cutoffs.json').write_text(json.dumps(output, indent=2))


if __name__=='__main__':
    main()
