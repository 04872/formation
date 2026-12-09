"""Paired polyline ASYM results against saved CBS-M(EBC, MC) runs."""
import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import median

from scripts.diagnostics.report_formation_comparison import name, read, values

NEW = ('asym_action', 'asym_vertex')
METHODS = ('C', *NEW, 'D')
PAIRS = (('C', 'asym_action'), ('C', 'asym_vertex'), ('asym_action', 'asym_vertex'),
         ('asym_action', 'D'), ('asym_vertex', 'D'), ('C', 'D'))
COUNTERS = ('ct_expanded', 'replans', 'affine_splits', 'affine_repeated',
            'affine_enlarged_splits', 'asym_quartet_splits', 'asym_nonquartet_splits',
            'asym_rank_deficient_splits', 'asym_candidate_positions', 'asym_banned_positions')


def export(path, rows):
    with path.open('w', newline='') as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def outcomes(root, old, cases):
    known_upper = {}
    for audit_root in (old, root):
        for file in (audit_root/'audit').glob('*__line__*.json'):
            a = read(file)
            for eps in (.10, .23):
                key = (a['id'], eps)
                if a['metrics']['safe'] is True and a['metrics'][f'pass_e{round(eps*100):03}'] is True:
                    known_upper[key] = min(a['reported_T'], known_upper.get(key, float('inf')))
    rows = []
    for case in cases:
        for eps in (.10, .23):
            times = set()
            for m in METHODS:
                source = root if m in NEW else old
                fn = name(case['id'], 'line', m, eps)
                r = read(source/'raw'/fn)
                if r is None:
                    raise RuntimeError(f'missing run {fn}')
                a = read(source/'audit'/fn)
                if r['status'] == 'success':
                    if a is None or a['reported_T'] != r['T'] or a['metrics']['safe'] is not True or a['metrics'][f'pass_e{round(eps*100):03}'] is not True:
                        raise RuntimeError(f'unverified successful path: {fn}')
                    times.add(r['T'])
                    if r['T'] > known_upper[case['id'],eps]:
                        raise ValueError(f'archived or new trajectory beats reported hard optimum: {fn}')
                if r['budget'] != 90 or (r['id'],r['space'],r['method'],r['epsilon']) != (case['id'],'line',m,eps):
                    raise ValueError(f'incomparable run {fn}')
                v = values(r, a, eps, 90)
                rows.append(dict(case_id=case['id'], map_id=case['map_id'], n=case['n'],
                                 density=case['density'], epsilon=eps, method=m,
                                 core=r['core'], status=r['status'], qualified=v['qualified'], elapsed=r['elapsed'],
                                 setup_s=r['setup_s'], search_s=r['elapsed']-r['setup_s'],
                                 capped=v['qualified_censored_s'], makespan=r['T'],
                                 **{key:r['counters'].get(key, 0) for key in COUNTERS}))
            if len(times) > 1:
                raise ValueError(f'different hard makespans on {case["id"]}, epsilon={eps}: {times}')
    return rows


def paired(subset, left, right):
    right_by_id = {r['case_id']: r for r in subset if r['method'] == right}
    pairs = [(l,right_by_id[l['case_id']]) for l in subset if l['method'] == left]
    both = [(l,r) for l,r in pairs if l['qualified'] and r['qualified']]
    left_only = [(l,r) for l,r in pairs if l['qualified'] and not r['qualified']]
    right_only = [(l,r) for l,r in pairs if r['qualified'] and not l['qualified']]
    diff = [l['elapsed']-r['elapsed'] for l,r in both]
    maps = Counter()
    for l,r in pairs:
        maps[l['map_id']] += int(r['qualified'])-int(l['qualified'])
    one_side = sum(l['capped']-r['capped'] for l,r in left_only+right_only)
    result = dict(left=left,right=right, tasks=len(pairs), both=len(both),
                  left_only=len(left_only),right_only=len(right_only),
                  neither=len(pairs)-len(both)-len(left_only)-len(right_only),
                  both_saved_s=sum(diff), only_saved_s=one_side, total_saved_s=sum(diff)+one_side,
                  both_median_saved_s=median(diff) if diff else None,
                  maps_net_left=sum(v<0 for v in maps.values()),
                  maps_net_right=sum(v>0 for v in maps.values()),maps_net_tie=sum(v==0 for v in maps.values()))
    for field in ('setup_s', 'search_s'):
        result['both_median_saved_'+field] = median(l[field]-r[field] for l,r in both) if both else None
    same_core = [(l,r) for l,r in pairs if l['core']==r['core']]
    result['same_core_tasks'] = len(same_core)
    result['same_core_only_left'] = sum(l['qualified'] and not r['qualified'] for l,r in same_core)
    result['same_core_only_right'] = sum(r['qualified'] and not l['qualified'] for l,r in same_core)
    result['same_core_total_saved_s'] = sum(l['capped']-r['capped'] for l,r in same_core)
    for side,idx in [('left',0),('right',1)]:
        for k in ('ct_expanded','replans','affine_splits','affine_repeated'):
            result[f'both_{side}_{k}'] = sum(p[idx][k] for p in both)
    return result


def md_table(head, rows):
    return '\n'.join('| '+' | '.join(str(x) for x in r)+' |' for r in (head,['---']*len(head),*rows))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/formation_cbs_asym'))
    parser.add_argument('--baseline', type=Path, default=Path('results/formation_cbs_comparison'))
    args=parser.parse_args()
    cases=read(args.root/'cases.json')
    if cases!=read(args.baseline/'cases.json'):
        raise ValueError('the ordered case manifests differ')
    rows=outcomes(args.root,args.baseline,cases)
    export(args.root/'outcomes.csv', rows)
    pairs=[]
    tasks=[]
    for eps in (.10,.23):
        ep=[r for r in rows if r['epsilon']==eps]
        for m in METHODS:
            subset=[r for r in ep if r['method']==m]
            good=[r for r in subset if r['qualified']]
            tasks.append([eps,m,len(good),sum(r['status']=='timeout' for r in subset),
                          ' / '.join(str(sum(r['n']==n for r in good)) for n in (4,6,8)),
                          ' / '.join(str(sum(r['density']==d for r in good)) for d in ('low','medium','high'))])
        for n in ('all',4,6,8):
            for density in ('all','low','medium','high'):
                subset=[r for r in ep if (n=='all' or r['n']==n) and (density=='all' or r['density']==density)]
                for left,right in PAIRS:
                    pairs.append(dict(epsilon=eps,n=n,density=density,**paired(subset,left,right)))
    export(args.root/'paired.csv',pairs)
    tables=[]
    for p in pairs:
        if p['density']==p['n']=='all':
            tables.append([p['epsilon'],p['left']+' → '+p['right'],p['both'],p['left_only'],
                           p['right_only'],p['neither'], round(p['both_saved_s'],2),
                           round(p['only_saved_s'],2),round(p['both_median_saved_s'],4),
                           f"{p['both_left_ct_expanded']:,} → {p['both_right_ct_expanded']:,}",
                           f"{p['both_left_replans']:,} → {p['both_right_replans']:,}"])
    (args.root/'report.md').write_text('# 折线仿射 ASYM 配对实验\n\n'
        '每档容差 180 个任务，每组规划预算 90 s。C 为单位置，D 为极大集合，均读取既有记录；'
        'asym_action 固定侧使用单动作禁令，asym_vertex 固定侧使用单位置禁令。四组均关闭三点判据。\n\n'
        +md_table(['容差 (m)','方法','合格','超时','4 / 6 / 8 车合格数','低 / 中 / 高密度合格数'],tasks)
        +'\n\n节时按左减右计算。共同成功使用实际时间，只有一方成功时另一方按 90 s 截尾。'
        'CT 和重规划累计数只统计该行的共同成功任务。\n\n'
        +md_table(['容差 (m)','对比','共同成功','仅左','仅右','均未成功','共同节时 (s)',
                   '单方成功净节时 (s)','共同节时中位数 (s)','共同 CT 展开','共同低层重规划'],tables)+'\n')


if __name__=='__main__':
    main()
