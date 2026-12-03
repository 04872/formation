"""Matched summaries. Budget-limited observations stay in the aggregate."""
import argparse
import json
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median,mean


def main(directory):
    rows=[json.loads(s) for s in (directory/'runs.jsonl').read_text().splitlines()]
    groups=defaultdict(lambda: [[],[]])
    for r in rows:
        key=(r['family'],r['mode'],r['n'],r['density'],r['epsilon'],r['seed'])
        groups[key][r['enabled']].append(r)
    budget=json.loads((directory/'settings.json').read_text())['timeout']
    def metrics(keys):
        totals=[[],[]]
        pairs=[]
        decisions=Counter()
        for key in keys:
            sides=groups[key]
            if len(sides[0])!=len(sides[1]):
                raise RuntimeError(key)
            for i in (0,1):
                totals[i].extend(sides[i])
            times=[median(min(r['wall_s'],budget) for r in side) for side in sides]
            statuses=[{r['status'] for r in side} for side in sides]
            if all(v=={'success'} for v in statuses):
                decisions['both_success']+=1
            if all('timeout' not in x and 'numerically_unresolved' not in x for x in statuses):
                decisions['both_resolved']+=1
                ratio=times[1]/times[0]
                decisions['over_10pct_faster']+=int(ratio<.9)
                decisions['over_10pct_slower']+=int(ratio>1.1)
            if times[1]<.9*times[0]: decisions['all_over_10pct_faster']+=1
            if any(r['certificate_prunes'] for r in sides[1]):decisions['has_prune']+=1
            if any(r['root_certificate_prunes'] for r in sides[1]):decisions['has_root_prune']+=1
            if all(r['single_prunes']>0 for r in sides[0]):decisions['has_single_prune']+=1
            pairs.append(times)
        result=dict(cases=len(keys),case_counts=dict(decisions),sides=[])
        for v in totals:
            result['sides'].append(dict(runs=len(v),statuses=dict(Counter(r['status'] for r in v)),
                elapsed_mean_ms=1000*mean(r['wall_s'] for r in v),capped_mean_ms=1000*mean(min(r['wall_s'],budget) for r in v),
                median_ms=1000*median(r['wall_s'] for r in v),
                cert_mean_ms=1000*mean(r['certificate_seconds'] for r in v),extra_prunes=sum(r['certificate_prunes'] for r in v),
                expanded=sum(r['expanded'] for r in v),mean_expanded=mean(r['expanded'] for r in v),
                single_prunes=sum(r['single_prunes'] for r in v),actions_removed=sum(r['single_dead_actions'] for r in v)))
        return result
    summary={}
    for family in ('forest','constructed'):
        for mode in ('incremental','tight_LB','loose_LB_plus_2'):
            keys=[k for k in groups if k[:2]==(family,mode)]
            summary[f'{family}/{mode}']=metrics(keys)
            if family=='constructed':
                for n in sorted({k[2] for k in keys}):
                    summary[f'{family}/{mode}/{n}']=metrics([k for k in keys if k[2]==n])
            if family=='forest' and mode=='incremental':
                for factor in (2,3,4):
                    for val in sorted({k[factor] for k in keys}):
                        name=['n','density','epsilon'][factor-2]
                        summary[f'{family}/{mode}/{name}={val}']=metrics([k for k in keys if k[factor]==val])
    (directory/'aggregate.json').write_text(json.dumps(summary,indent=2))
    for k,v in summary.items():
        a,b=v['sides']
        print(k,v['cases'],
              '/'.join(f"{s['elapsed_mean_ms']:.2f}" for s in (a,b)),
              '/'.join(str(s['statuses'].get('timeout',0)) for s in (a,b)),
              '/'.join(f"{s['mean_expanded']:.1f}" for s in (a,b)),
              round(b['cert_mean_ms'],2),b['extra_prunes'],v['case_counts'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',nargs='?',type=Path,default=Path('results/bary_prune'))
    main(parser.parse_args().directory)
