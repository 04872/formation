"""Aggregate by map to avoid treating timing repeats as independent instances."""
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

OUT = Path('results/affine_adaptive_split')
VARIANTS = ('original','skip','adaptive')
COUNTERS = ('ct_expanded', 'ct_generated', 'replans', 'replan_requests',
            'adaptive_changed','adaptive_saved_children','certificate_splits',
            'split_collision_fallback','split_no_certificate_fallback','split_other_fallback')


def aggregate(stream, repetitions):
    by = defaultdict(lambda: defaultdict(list))
    for line in stream.read_text().splitlines():
        r = json.loads(line)
        key = tuple(r[k] for k in ('dataset','family','n','density','epsilon','seed'))
        assert r['status'] in ('success','timeout','unreachable_single','infeasible')
        if r['status'] == 'success':
            assert r['audit_status'] == 'pass'
        by[key][r['variant']].append(r)
    for vs in by.values():
        assert all(sorted(r['repeat'] for r in vs[v]) == list(range(repetitions)) for v in VARIANTS)
        assert len({r['T'] for rows in vs.values() for r in rows if r['status']=='success'}) <= 1

    def done(rows):
        return all(r['status']=='success' for r in rows)

    def measure(rows, field):
        if field == 'wall_s':
            return median(r['wall_s'] for r in rows)
        return median(r['counters'].get(field,0) for r in rows)

    result = {}
    scopes = dict(all=list(by), original=[k for k in by if k[0]=='original'],
                  holdout=[k for k in by if k[0]=='holdout'])
    scopes.update({f'n{n}':[k for k in by if k[2]==n] for n in (4,5,6,8)})
    for scope, keys in scopes.items():
        stable = [k for k in keys if all(done(by[k][v]) for v in VARIANTS)]
        entry = dict(conditions=len(keys), stable_shared=len(stable))
        for v in VARIANTS:
            success_counts = [sum(r['status']=='success' for r in by[k][v]) for k in keys]
            reported = {}
            for prefix in ('cert_candidates_', 'cert_nonempty_', 'cert_enqueued_'):
                if stable and by[stable[0]][v][0]['measure']:
                    reported[prefix] = [sum(int(measure(by[k][v],prefix+str(b))) for k in stable)
                                        for b in range(5)]
            entry[v] = dict(successes_by_repetition=[sum(any(r['repeat']==i and r['status']=='success'
                                                              for r in by[k][v]) for k in keys)
                                                     for i in range(repetitions)],
                            maps_by_times_succeeded=dict(Counter(success_counts)),
                            capped_all_seconds=sum(median(min(r['wall_s'], r['timeout_s']) for r in by[k][v])
                                                   for k in keys),
                            stable_totals={field:sum(measure(by[k][v],field) for k in stable)
                                           for field in ('wall_s',*COUNTERS)},
                            **reported)
        transitions = Counter()
        comparison = []
        for k in stable:
            a,b = by[k]['skip'],by[k]['adaptive']
            original=by[k]['original']
            # Skipping an impossible child preserves every queued path and node.
            for field in ('ct_expanded','ct_generated'):
                assert measure(a,field) == measure(original,field)
            old,new = measure(a,'ct_expanded'),measure(b,'ct_expanded')
            transitions['lower' if new<old else 'higher' if new>old else 'equal']+=1
            comparison.append(dict(case=k, skip_ct=old, adaptive_ct=new,
                                   skip_seconds=measure(a,'wall_s'), adaptive_seconds=measure(b,'wall_s')))
        entry['adaptive_vs_skip_expansions']=dict(transitions)
        entry['time_changes']=sorted(comparison,key=lambda c:c['adaptive_seconds']-c['skip_seconds'])
        result[scope] = entry
    return result


def main():
    for phase,repetitions in (('final',3),('timing',1)):
        root=OUT/phase
        figures=aggregate(root/'runs.jsonl',repetitions)
        (root/'by_case.json').write_text(json.dumps(figures,indent=2))


if __name__=='__main__':
    main()
