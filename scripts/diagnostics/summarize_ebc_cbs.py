"""Check paired makespans, summarize censored runtimes and matched CT work."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def write_table(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(out):
    with (out/'runs.csv').open() as f:
        rows = list(csv.DictReader(f))
    optimum = {}
    blocks = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ('space','scene','n','epsilon'))
        if row['status'] == 'success':
            assert optimum.setdefault(key,row['T']) == row['T'], (key,row['T'],optimum[key])
        blocks[tuple(row[k] for k in ('mc','space','epsilon','method'))].append(row)
    summary = []
    for (mc, space, eps, method), part in sorted(blocks.items()):
        success = sum(r['status']=='success' for r in part)
        spent = sum(min(float(r['elapsed']),float(r['budget'])) for r in part)
        summary.append(dict(mc=mc,space=space,epsilon=eps,method=method,total=len(part),
                            success=success,timeout=sum(r['status']=='timeout' for r in part),
                            capped_seconds=round(spent,3)))
    write_table(out/'summary.csv', summary)
    paired = []
    for mc in sorted(set(r['mc'] for r in rows)):
        for a,b in [('baseline','group'),('baseline','three'),('group','full'),('three','full')]:
            def method_rows(method):
                return {tuple(r[k] for k in ('space','scene','n','epsilon')):r
                        for r in rows if r['mc']==mc and r['method']==method}
            aa, bb = method_rows(a), method_rows(b)
            assert aa.keys() == bb.keys()
            common = [k for k in aa if aa[k]['status']==bb[k]['status']=='success']
            results = dict(mc=mc,left=a,right=b,queries=len(aa),both_solved=len(common),
                           left_only=sum(aa[k]['status']=='success' and bb[k]['status']!='success' for k in aa),
                           right_only=sum(bb[k]['status']=='success' and aa[k]['status']!='success' for k in aa),
                           median_wall_ratio=round(median(float(bb[k]['elapsed'])/float(aa[k]['elapsed'])
                                                         for k in common),3))
            for metric in ('elapsed','ct_expanded','replans','low_expanded','affine_repeated'):
                for label,tab in [('left',aa),('right',bb)]:
                    results[label+'_'+metric] = round(sum(float(tab[k][metric]) for k in common),3)
            paired.append(results)
    write_table(out/'paired.csv',paired)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('results/ebc_cbs'))
    summarize(p.parse_args().out)
