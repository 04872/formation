"""Summarize completed matched formation runs and independent trajectory audits.

Run after (or during) experiments; no planning or trajectory validation is
started. Missing raw files are pending, never failures. A missing audit is
unknown, never a passed or failed safety/affine check.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean
from math import degrees

DEFAULT_ROOT = Path('results/formation_cbs_comparison')
HORIZONS = (20, 60, 90)
TOLERANCES = (.10, .23)
METRICS = ('T', 'duration_s', 'formation_l1_sum', 'affine_max_upper',
           'ad_layer_mean_rad', 'cd_layer_mean_m', 'mean_permanent_arrival_s')
COMPARISONS = (('line', 'A', 'B'), ('line', 'C', 'D'),
               ('line', 'D', 'full'), ('line', 'native20', 'full'),
               ('line', 'swarm20', 'full'), ('ack', 'scmp', 'full'))
NATIVE = {'native20', 'swarm20', 'scmp'}


def name(case_id, space, method, eps):
    tag = 'native' if method in NATIVE else f'e{round(eps * 100):03d}'
    return f'{case_id}__{space}__{method}__{tag}.json'


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def values(raw, audit, eps, cutoff):
    if raw is None:
        return None
    elapsed = raw['elapsed']
    returned = raw['status'] == 'success' and elapsed <= cutoff
    metrics = audit['metrics'] if audit is not None and returned else {}
    safe = metrics.get('safe')
    affine = metrics.get(f'pass_e{round(eps*100):03d}')
    # A non-success or a solution after this cutoff cannot pass by the cutoff.
    qualified = (False if not returned else
                 False if safe is False or affine is False else
                 True if safe is True and affine is True else None)
    v = dict(status=raw['status'], elapsed_s=elapsed, returned=returned,
             censored_s=min(elapsed, cutoff), audit_available=audit is not None and returned,
             safe=safe, affine=affine, qualified=qualified,
             qualified_censored_s=elapsed if qualified is True else (cutoff if qualified is False else None),
             cutoff_timeout=(not returned and (raw['status'] == 'timeout' or elapsed > cutoff)),
             over_affine=(returned and affine is False))
    v['T'] = raw.get('T') if returned else None
    v['duration_s'] = raw.get('duration_s') if returned else None
    for k in METRICS[2:]:
        v[k] = metrics.get(k)
    return v


def avg(rows, key):
    v = [x[key] for x in rows if x.get(key) is not None]
    return mean(v) if v else None


def describe(rows, prefix):
    result = {}
    for key in ('elapsed_s', 'censored_s') + METRICS:
        result[prefix + key] = avg(rows, key)
    return result


def counts(rows):
    # Raw outcomes include solver errors and timeouts explicitly, rather than
    # conflating those with infeasibility. Audit percentages have explicit
    # audited denominators, so a missing audit cannot bias pass rates.
    returned = [x for x in rows if x['returned']]
    audited_safe = [x for x in returned if x['safe'] is not None]
    audited_affine = [x for x in returned if x['affine'] is not None]
    audited_joint = [x for x in returned if x['qualified'] is not None]
    out = dict(completed=len(rows), returned=len(returned),
               returned_rate=len(returned)/len(rows) if rows else None,
               safe_known=len(audited_safe), safe_pass=sum(x['safe'] is True for x in audited_safe),
               affine_known=len(audited_affine), affine_pass=sum(x['affine'] is True for x in audited_affine),
               qualified_known=len(audited_joint), qualified_pass=sum(x['qualified'] is True for x in audited_joint),
               audit_pending=sum(not x['audit_available'] for x in returned),
               safe_arrival=sum(x['safe'] is True for x in rows),
               safe_arrival_rate=sum(x['safe'] is True for x in rows)/len(rows) if rows else None,
               safe_unknown=sum(x['returned'] and x['safe'] is None for x in rows),
               qualified_all_rate=sum(x['qualified'] is True for x in rows)/len(rows) if rows else None,
               qualified_unknown=sum(x['qualified'] is None for x in rows),
               cutoff_timeout=sum(x['cutoff_timeout'] for x in rows),
               over_affine=sum(x['over_affine'] for x in rows),
               statuses=dict(Counter(x['status'] for x in rows)))
    for numerator, denominator, target in (('safe_pass','safe_known','safe_rate'),
                                            ('affine_pass','affine_known','affine_rate'),
                                            ('qualified_pass','qualified_known','qualified_rate')):
        out[target] = out[numerator] / out[denominator] if out[denominator] else None
    out.update(describe([x for x in audited_safe if x['safe']], 'safe_mean_'))
    return out


def quantile(values, p):
    values = sorted(values)
    if not values:
        return None
    index = (len(values)-1)*p
    i = int(index)
    return values[i] + (values[min(i+1, len(values)-1)]-values[i])*(index-i)


def qualification_summary(rows):
    paired = [r for r in rows if r['paired']]
    known = [r for r in paired if r['left']['qualified'] is not None and r['right']['qualified'] is not None]
    classes = {
        'both': [r for r in known if r['left']['qualified'] and r['right']['qualified']],
        'left_only': [r for r in known if r['left']['qualified'] and not r['right']['qualified']],
        'right_only': [r for r in known if not r['left']['qualified'] and r['right']['qualified']],
        'neither': [r for r in known if not r['left']['qualified'] and not r['right']['qualified']],
    }
    result = dict(qualification_known=len(known), qualification_unknown=len(paired)-len(known))
    for label, group in classes.items():
        result['q_'+label] = len(group)
        result['q_'+label+'_censored_difference_sum_s'] = sum(
            r['left']['qualified_censored_s']-r['right']['qualified_censored_s'] for r in group)
    result['q_total_censored_difference_sum_s'] = sum(
        r['left']['qualified_censored_s']-r['right']['qualified_censored_s'] for r in known)
    for side in ('left', 'right'):
        result['q_'+side+'_timeout'] = sum(r[side]['cutoff_timeout'] for r in paired)
        result['q_'+side+'_over_affine'] = sum(r[side]['over_affine'] for r in paired)
        result['q_'+side+'_unsafe'] = sum(r[side]['safe'] is False for r in paired)
        result['q_'+side+'_unknown'] = sum(r[side]['qualified'] is None for r in paired)
    both = classes['both']
    diffs = [r['left']['elapsed_s']-r['right']['elapsed_s'] for r in both]
    ratios = [r['left']['elapsed_s']/r['right']['elapsed_s'] for r in both if r['right']['elapsed_s'] > 0]
    result['q_left_faster'] = sum(x < 0 for x in diffs)
    result['q_right_faster'] = sum(x > 0 for x in diffs)
    result['q_tied'] = sum(x == 0 for x in diffs)
    result['q_ratio_count'] = len(ratios)
    for label, vals in (('difference_s', diffs), ('ratio', ratios)):
        for name, p in (('q25', .25), ('median', .5), ('q75', .75)):
            result['q_'+label+'_'+name] = quantile(vals, p)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    args = p.parse_args()
    root = args.root
    cases = read(root/'cases.json')
    if cases is None:
        p.error(f'missing {root / "cases.json"}')
    cache = {}
    def lookup(case, space, method, eps):
        file = name(case['id'], space, method, eps)
        if file not in cache:
            raw = read(root/'raw'/file)
            audit = read(root/'audit'/file)
            if raw is not None and (raw['id'] != case['id'] or raw['space'] != space or raw['method'] != method):
                raise ValueError(f'raw metadata does not match {file}')
            if audit is not None and (raw is None or audit['id'] != case['id'] or
                                      audit['space'] != space or audit['method'] != method or
                                      audit['source_status'] != raw['status'] or
                                      audit['reported_T'] != raw['T']):
                raise ValueError(f'audit metadata does not match raw record {file}')
            cache[file] = raw, audit
        return cache[file]

    individual, pairs = [], []
    methods = {'line': ('A', 'B', 'C', 'D', 'full', 'native20', 'swarm20'),
               'ack': ('full', 'scmp')}
    for case in cases:
        for eps in TOLERANCES:
            for cutoff in HORIZONS:
                base = dict(case_id=case['id'], map_id=case['map_id'], n=case['n'],
                            density=case['density'], family=case['family'], epsilon=eps, cutoff_s=cutoff)
                for space, group in methods.items():
                    for method in group:
                        raw, audit = lookup(case, space, method, eps)
                        individual.append(dict(base, space=space, method=method,
                                               value=values(raw, audit, eps, cutoff)))
                for space, left, right in COMPARISONS:
                    lraw, laudit = lookup(case, space, left, eps)
                    rraw, raudit = lookup(case, space, right, eps)
                    lv, rv = values(lraw, laudit, eps, cutoff), values(rraw, raudit, eps, cutoff)
                    pairs.append(dict(base, space=space, left_method=left, right_method=right,
                                      left=lv, right=rv, paired=lv is not None and rv is not None))

    # Stratification includes total and every size/density combination.
    strata = lambda row: (('all', 'all'), (row['n'], 'all'), ('all', row['density']),
                          (row['n'], row['density']))
    groups = defaultdict(list)
    for row in individual:
        for n, density in strata(row):
            groups[row['space'], row['method'], row['epsilon'], row['cutoff_s'], n, density].append(row)
    table = []
    for (space, method, eps, cutoff, n, density), rows in sorted(groups.items(), key=lambda x: str(x[0])):
        completed = [r['value'] for r in rows if r['value'] is not None]
        table.append(dict(space=space, method=method, epsilon=eps, cutoff_s=cutoff, n=n,
                          density=density, expected=len(rows), pending=len(rows)-len(completed),
                          maps_expected=len({r['map_id'] for r in rows}),
                          maps_completed=len({r['map_id'] for r in rows if r['value'] is not None}),
                          maps_returned=len({r['map_id'] for r in rows if r['value'] and r['value']['returned']}),
                          **counts(completed)))

    groups = defaultdict(list)
    for row in pairs:
        for n, density in strata(row):
            groups[row['space'], row['left_method'], row['right_method'], row['epsilon'], row['cutoff_s'], n, density].append(row)
    pair_table = []
    for (space, left, right, eps, cutoff, n, density), rows in sorted(groups.items(), key=lambda x: str(x[0])):
        paired = [r for r in rows if r['paired']]
        both = [r for r in paired if r['left']['returned'] and r['right']['returned']]
        left_only = [r for r in paired if r['left']['returned'] and not r['right']['returned']]
        right_only = [r for r in paired if r['right']['returned'] and not r['left']['returned']]
        neither = [r for r in paired if not r['left']['returned'] and not r['right']['returned']]
        both_qualified = [r for r in both if r['left']['qualified'] is True and r['right']['qualified'] is True]
        d = dict(space=space, left=left, right=right, epsilon=eps, cutoff_s=cutoff, n=n, density=density,
                 expected=len(rows), paired=len(paired), pending=len(rows)-len(paired),
                 maps_expected=len({r['map_id'] for r in rows}), maps_paired=len({r['map_id'] for r in paired}),
                 both_returned=len(both), left_only=len(left_only), right_only=len(right_only),
                 neither_returned=len(neither), both_qualified=len(both_qualified),
                 t_equal=sum(r['left']['T'] == r['right']['T'] for r in both_qualified),
                 t_unequal=sum(r['left']['T'] != r['right']['T'] for r in both_qualified),
                 left_only_censored_difference_sum_s=sum(r['left']['censored_s']-r['right']['censored_s'] for r in left_only),
                 right_only_censored_difference_sum_s=sum(r['left']['censored_s']-r['right']['censored_s'] for r in right_only),
                 total_censored_difference_sum_s=sum(r['left']['censored_s']-r['right']['censored_s'] for r in paired))
        for side in ('left', 'right'):
            d.update(describe([r[side] for r in both], 'both_'+side+'_mean_'))
            d.update(describe([r[side] for r in both_qualified], 'qualified_'+side+'_mean_'))
        d.update(qualification_summary(rows))
        pair_table.append(d)
    by_map = defaultdict(list)
    for row in pairs:
        by_map[row['space'], row['left_method'], row['right_method'], row['epsilon'],
               row['cutoff_s'], row['map_id'], row['density']].append(row)
    map_table = []
    for (space, left, right, eps, cutoff, map_id, density), rows in sorted(by_map.items()):
        paired = sum(r['paired'] for r in rows)
        map_table.append(dict(space=space, left=left, right=right, epsilon=eps, cutoff_s=cutoff,
                              map_id=map_id, density=density, expected=len(rows), paired=paired,
                              pending=len(rows)-paired, **qualification_summary(rows)))
    output = dict(definitions=dict(returned='status success and elapsed <= cutoff',
                 pending='missing raw file, excluded from all denominators',
                 audit='only returned solutions with known independent audit are included in the corresponding audit rate',
                 qualified='returned, audit safe and affine pass at selected epsilon',
                 censor='raw return analysis: min(recorded elapsed, cutoff)',
                 qualified_censor='qualified solution elapsed, otherwise cutoff; audit unknown excluded; negative left-minus-right favors left',
                 completed_rates='safe and qualified counts divided by all completed raw tasks; unknown counts reported separately',
                 quartiles='linear interpolation at 25%, 50%, 75% across paired both-qualified cases; ratio is left/right',
                 quality='both-returned and both-qualified conditional means are reported separately',
                 t_consistency='T equality among both-qualified runs; inspect hard-constraint comparisons'),
                 individual=table, pairs=pair_table, maps=map_table)
    (root/'comparison_summary.json').write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')
    with (root/'comparison_pairs.jsonl').open('w') as f:
        for row in pairs:
            f.write(json.dumps(row, allow_nan=False, separators=(',', ':'))+'\n')
    for filename, rows in (('comparison_individual.csv', table), ('comparison_paired.csv', pair_table), ('comparison_maps.csv', map_table)):
        with (root/filename).open('w', newline='') as f:
            w=csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v for k,v in r.items()} for r in rows)
    write_markdown(root, table, pair_table)


def write_markdown(root, table, pairs):
    lines = ['# 编队规划对比汇总', '',
             '本报告为当前快照。缺失原始记录视为未返回，不计入失败或配对分母；缺失审计视为未知。',
             '返回率为截止时间内求解成功数 / 已完成记录数。安全到达和合格均以全部已完成记录为分母，未决另列；有明确审计结论的条件通过率见 CSV。',
             '配对只包括两侧均有原始记录的实例。合格计时以合格解耗时为准，截止时间内无合格解计截止时间；审计未决的配对不计入合格配对。左减右为负代表左侧较快。返回口径的截尾统计另见 CSV。', '',
             '## 全部分层概览', '',
             '| 空间 | 方法 | ε | 截止秒 | 已完成/总数 | 返回 | 安全到达/完成 | 合格/完成 | 合格未决 | 地图覆盖（完成/总数） |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def frac(a,b): return f'{a}/{b}'
    for r in table:
        if r['n'] != 'all' or r['density'] != 'all': continue
        lines.append(f"| {r['space']} | {r['method']} | {r['epsilon']:.2f} | {r['cutoff_s']} | {frac(r['completed'],r['expected'])} | {frac(r['returned'],r['completed'])} | {frac(r['safe_arrival'],r['completed'])} | {frac(r['qualified_pass'],r['completed'])} | {r['qualified_unknown']} | {frac(r['maps_completed'],r['maps_expected'])} |")
    lines += ['', '## 合格解配对概览', '',
              '| 空间 | 对比 | ε | 截止秒 | 配对/总数 | 双合格 | 仅左 | 仅右 | 均不合格 | 未决 | 左超时/超差 | 右超时/超差 | 截尾贡献：双/仅左/仅右/均不合格（秒） |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in pairs:
        if r['n'] != 'all' or r['density'] != 'all': continue
        contribution = ' / '.join(f"{r['q_'+k+'_censored_difference_sum_s']:.2f}" for k in ('both','left_only','right_only','neither'))
        lines.append(f"| {r['space']} | {r['left']} / {r['right']} | {r['epsilon']:.2f} | {r['cutoff_s']} | {frac(r['paired'],r['expected'])} | {r['q_both']} | {r['q_left_only']} | {r['q_right_only']} | {r['q_neither']} | {r['qualification_unknown']} | {r['q_left_timeout']}/{r['q_left_over_affine']} | {r['q_right_timeout']}/{r['q_right_over_affine']} | {contribution} |")
    lines += ['', '## 双方合格的配对耗时', '',
              '| 空间 | 对比 | ε | 截止秒 | 左快/右快/持平 | 时间差 Q1/中位数/Q3（秒） | 左/右耗时比 Q1/中位数/Q3 |',
              '|---|---|---:|---:|---:|---:|---:|']
    def fmt(x):
        return '—' if x is None else f'{x:.3f}'
    for r in pairs:
        if r['n'] != 'all' or r['density'] != 'all': continue
        diff = ' / '.join(fmt(r['q_difference_s_'+k]) for k in ('q25','median','q75'))
        ratio = ' / '.join(fmt(r['q_ratio_'+k]) for k in ('q25','median','q75'))
        lines.append(f"| {r['space']} | {r['left']} / {r['right']} | {r['epsilon']:.2f} | {r['cutoff_s']} | {r['q_left_faster']}/{r['q_right_faster']}/{r['q_tied']} | {diff} | {ratio} |")
    lines += ['', '## 安全返回轨迹的质量', '',
              '各数值先在单条轨迹上计算，再在该方法 90 s 内安全到达的实例上等权取均值。不同方法的成功子集可能不同，共同合格子集的对应均值另见配对表。原生方法的路径在两档容差下相同，只列一次。直线队形偏差采用物理坐标的累计 L1 距离，除以 0.5 m 格距可换算成原论文的格单位；AD 和 CD 对离散时间层取平均。', '',
              '| 空间 | 方法 | 规划容差 m | 安全条数 | 完工时间 s | 平均永久到达时间 s | 最大仿射偏差上界 m | 累计队形偏差 | AD ° | CD m |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in table:
        if r['n'] != 'all' or r['density'] != 'all' or r['cutoff_s'] != 90: continue
        if r['method'] not in NATIVE and r['method'] != 'full': continue
        if r['method'] in NATIVE and r['epsilon'] != TOLERANCES[0]: continue
        eps = '—' if r['method'] in NATIVE else f"{r['epsilon']:.2f}"
        ad = r['safe_mean_ad_layer_mean_rad']
        fields = [r['safe_mean_duration_s'],r['safe_mean_mean_permanent_arrival_s'],
                  r['safe_mean_affine_max_upper'],r['safe_mean_formation_l1_sum'],
                  None if ad is None else degrees(ad),r['safe_mean_cd_layer_mean_m']]
        lines.append(f"| {r['space']} | {r['method']} | {eps} | {r['safe_arrival']} | " +
                     ' | '.join(fmt(x) for x in fields) + ' |')
    lines += ['', '双方合格的时间差和比值中位数、四分位数、左右快慢计数，分组超时与超差数量，以及逐地图结果见 `comparison_paired.csv` 和 `comparison_maps.csv`。规模、密度及完整机器可读结果见 `comparison_summary.json`；逐实例记录见 `comparison_pairs.jsonl`。', '']
    (root/'comparison_report.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
