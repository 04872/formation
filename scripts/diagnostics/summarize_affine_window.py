"""Summarize completed matched CBS runs separately from budget-censored runs."""
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from statistics import mean, median


folder = Path('results/affine_window_cbs/paired')
variants = ['none','triangle','layer','reject','window']


def read(name):
    return [json.loads(l) for l in (folder/name).read_text().splitlines()]


def metrics(records):
    keys = ['ct_generated','ct_expanded','replans','window_calls','window_prunes','window_root_prunes',
            'window_unsupported','forced_nodes','forced_replan_requests','wall_s','window_seconds']
    return {s:sum(r.get(s,0) for r in records) for s in keys}


def process(rows):
    groups = defaultdict(lambda:defaultdict(dict))
    for r in rows:
        key = tuple(r.get(k) for k in ('n','density','seed','epsilon','copies'))
        groups[r['family'],r['mode']][key][r['variant']] = r
        if r['status'] in ('error','numerically_unresolved') or r['audit_status']=='fail':
            raise ValueError((r['key'],r['status'],r.get('error'),r.get('audit_error')))
    out = {}
    for (family,mode), cases in groups.items():
        for row in cases.values():
            resolved = {(r['status'],r['T']) for r in row.values() if r['status']!='timeout'}
            if len(resolved)>1:
                raise ValueError(('different answers',family,mode,resolved))
        data = {}
        for v in variants:
            a = [p[v] for p in cases.values() if v in p]
            if a:
                data[v] = dict(status=dict(Counter(r['status'] for r in a)),mean_ms=1000*mean(r['wall_s'] for r in a),
                              median_ms=1000*median(r['wall_s'] for r in a),totals=metrics(a))
        for v,w in [('triangle','window'),('layer','window'),('reject','window')]:
            a = [p for p in cases.values() if v in p and w in p]
            if not a: continue
            ok = [p for p in a if all(p[x]['status'] in ('success','infeasible') for x in (v,w))]
            data[f'{v}_vs_{w}'] = dict(outcomes=dict(Counter('/'.join((p[v]['status'],p[w]['status'])) for p in a)),
                                      completed=len(ok),matched=[metrics([p[x] for p in ok]) for x in (v,w)])
        out[f'{family}/{mode}'] = data
    return out


if __name__ == '__main__':
    rows = read('runs.jsonl')
    summary = process(rows)
    (folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(len(rows),'total,',sum(r['audit_status']=='pass' for r in rows),'audited trajectories')
    for name,data in summary.items():
        print(name)
        for v in variants:
            if v in data:
                z=data[v]
                print(v,z['status'],round(z['mean_ms'],1),round(z['median_ms'],1),
                      z['totals']['window_prunes'],z['totals']['forced_nodes'])
        z=data['triangle_vs_window']
        print('matched',z['completed'],[{s: round(m[s],4) for s in ('ct_generated','ct_expanded','replans','wall_s','window_seconds')} for m in z['matched']])
