"""Report matched completed CBS runs separately from capped runs."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path, nargs='?', default=Path('results/bary_cbs'))
    args = p.parse_args()
    by_pair = defaultdict(dict)
    for line in csv.DictReader((args.output/'runs.csv').open()):
        key = tuple(line[k] for k in ('family','mode','n','density','seed','epsilon','repeat'))
        by_pair[key][int(line['enabled'])] = line
    group = defaultdict(list)
    for key, pair in by_pair.items():
        group[key[:2]].append([pair[i] for i in (0,1)])
    stats = {}
    for (family,mode), pairs in group.items():
        complete = [p for p in pairs if all(r['status'] in ('success','infeasible','unreachable_single') for r in p)]
        fields = ('ct_expanded','ct_generated','ct_popped','replans','replan_requests','initial_plans',
                  'cert_calls','cert_pruned','cert_root','cert_s','wall_s')
        def aggregate(rows):
            return {f:[sum(float(p[i][f]) for p in rows) for i in (0,1)] for f in fields}
        stats[f'{family}/{mode}'] = dict(pairs=len(pairs), both_complete=len(complete),
             outcomes=dict(Counter('/'.join(r['status'] for r in p) for p in pairs)),
             matched_totals=aggregate(complete), all_totals=aggregate(pairs),
             matched_node_reduction_pairs=sum(int(p[1]['ct_expanded'])<int(p[0]['ct_expanded']) for p in complete),
             matched_replan_reduction_pairs=sum(int(p[1]['replans'])<int(p[0]['replans']) for p in complete),
             all_wall_ms=[1000*mean(float(p[i]['wall_s']) for p in pairs) for i in (0,1)],
             all_median_ms=[1000*median(float(p[i]['wall_s']) for p in pairs) for i in (0,1)])
    (args.output/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')


if __name__ == '__main__':
    main()
