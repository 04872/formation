"""Compare source CT nodes with the certified group split at their actual ancestors."""
import argparse
import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

from formation.bary_prune import cbs, curve_cbs
from scripts.experiments.benchmark_cbs_space_ablation import setup


class Limit(Exception):
    pass


def fixed_prefix(space, scene, n, T, eps, group, limit):
    s, _, _, _, _ = setup(space,scene,n,True,group,float('inf'),eps)
    records=[]
    parent={(frozenset(),)*n:-1}
    current=-1
    mod=cbs if space=='line' else curve_cbs
    push=mod.heappush
    check=s.rejected

    def enqueue(heap,entry):
        # CT entry 3 is the constraint tuple. Both low-level solvers use other shapes.
        if len(entry)==4:
            parent[entry[2]]=current
        return push(heap,entry)

    def record(bans,h,k):
        nonlocal current
        current=len(records)
        result=check(bans,h,k)
        records.append((parent.pop(bans),bans,k,result))
        if len(records)>=limit:
            raise Limit
        return result

    with patch.object(mod,'heappush',enqueue),patch.object(s,'rejected',record):
        try:
            s.horizon(T)
        except Limit:
            pass
    return records,s


def ancestor_product(s,space,bans,T,k):
    paths=tuple(s.plan(i,b,T) for i,b in enumerate(bans))
    s.grouped=True
    before=s.s['certificate_splits']
    if space=='arc':
        motion=[s.lattice.primitives[p[k-1]] for p in paths]
        conflict=s.checker.check(motion)
        assert conflict is not None
        if conflict.kind!='affine':
            return None
        children=s.split(bans,paths,T,k,conflict)
        members=conflict.agents
    else:
        h,split=s.conflict(paths)
        assert h==k
        children=s.split_bans(bans,paths,T,k,split)
        members=[i for i,_ in split]
    if s.s['certificate_splits']==before:
        return None
    return k,[(int(i),{v for _,_,v in forbidden}) for i,forbidden in children],tuple(map(int,members))


def label(s,space,product,bans,T):
    k,live,members=product
    kept=dict(live)
    # Omitted children have an empty complement at the ancestor, also at this descendant.
    all_inside=True
    intersects=True
    witness=[]
    for i in members:
        ids=(s.layers(i,bans[i],T)[1][k] if space=='arc' else s.id_layers(i,bans[i],T)[k])
        assert ids
        if i in kept:
            size=sum(v in kept[i] for v in ids)
            all_inside &= size==len(ids)
            intersects &= size>0
        else:
            size=len(ids)
        witness.append([i,len(ids),size])
    return ('whole' if all_inside else 'partial' if intersects else 'disjoint'),witness


def audit(job):
    out,space,scene,n,T,eps,limit=job
    name=f'{space}_{scene}_{n}_e{eps}_T{T}'
    totals=Counter()
    records,s=fixed_prefix(space,scene,n,T,eps,False,limit)
    group_records,_=fixed_prefix(space,scene,n,T,eps,True,limit)
    matched=min(len(records),len(group_records))
    for tag,rows in [('point',records),('group',group_records)]:
        totals[tag+'_checked']=len(rows)
        totals[tag+'_pruned']=sum(r[3] for r in rows)
        totals[tag+'_matched_pruned']=sum(r[3] for r in rows[:matched])
    totals['matched']=matched
    products={}
    def at(index):
        if index not in products:
            _,b,k,_=records[index]
            products[index]=ancestor_product(s,space,b,T,k)
        return products[index]
    with gzip.open(out/(name+'.jsonl.gz'),'wt') as f:
        for idx,(par,bans,k,pruned) in enumerate(records):
            if not pruned:
                continue
            category='none'
            ancestor=par
            evidence=None
            depth=0
            while ancestor>=0:
                depth+=1
                product=at(ancestor)
                if product is not None:
                    relation,sizes=label(s,space,product,bans,T)
                    if relation=='whole':
                        category='whole'
                        evidence=dict(ancestor=ancestor,distance=depth,layer=product[0],
                                      candidate_and_in_ban=sizes,live_bans=[(i,sorted(b)) for i,b in product[1]])
                        totals['direct_whole' if depth==1 else 'higher_whole']+=1
                        break
                    if relation=='partial':
                        category='partial'
                ancestor=records[ancestor][0]
            totals[category]+=1
            # If three-point checking is skipped AT the rejected node, can its current
            # conflict generate zero children using the group certificate alone?
            self_product=at(idx)
            closed=self_product is not None and not self_product[1]
            totals['self_zero_children']+=int(closed)
            print(json.dumps(dict(node=idx,parent=par,first=k,relation=category,
                                  self_zero_children=closed,bans=[sorted(b) for b in bans],
                                  evidence=evidence)),file=f)
    result=dict(space=space,scene=scene,n=n,T=T,epsilon=eps,**totals)
    print(name,totals['point_pruned'],totals['whole'],totals['partial'],totals['none'],flush=True)
    return result


def paired_children(space,scene,n,T,eps,limit):
    records,s=fixed_prefix(space,scene,n,T,eps,False,limit)
    counts=Counter()
    example=None
    for idx,(_,bans,k,pruned) in enumerate(records):
        if pruned:
            continue
        product=ancestor_product(s,space,bans,T,k)
        if product is None:
            continue
        counts['certificate_parents']+=1
        _,branches,agents=product
        live=dict(branches)
        for i in agents:
            path=s.plan(i,bans[i],T)
            v=path[k-1 if space=='arc' else k]
            def child(ids):
                return bans[:i]+(bans[i]|frozenset((k,-1,j) for j in ids),)+bans[i+1:]
            p=child([v])
            if s.plan(i,p[i],T) is None:
                counts['point_single_unreachable']+=1
                continue
            pre=s.rejected(p,T,k)
            if i not in live:
                counts['same_member_child_skipped_after_point_'+('reject' if pre else 'pass')]+=1
                continue
            g=child(live[i])
            assert s.plan(i,g[i],T) is not None
            post=s.rejected(g,T,k)
            assert not pre or post
            counts['both_reject' if pre else 'new_reject' if post else 'both_pass']+=1
            if not pre and post and example is None:
                example=dict(parent=idx,member=int(i),k=k,current=v,new_bans=sorted(live[i]),
                             parent_bans=[sorted(b) for b in bans])
    return dict(space=space,n=n,T=T,epsilon=eps,checked=len(records),counts=counts,example=example)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('results/cbs_space_overlap'))
    p.add_argument('--common-space',action='store_true',help='same CT, primitive splits, low-level tie breaking and curve checker in both spaces')
    p.add_argument('--children',action='store_true',help='pair point and group children at the same parent')
    p.add_argument('--nodes',type=int,default=20000)
    p.add_argument('--next-horizon', action='store_true',help='probe the next staggered horizon in each space')
    p.add_argument('--jobs',type=int,default=3)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.common_space:
        rows=[]
        for n in (6,8):
            for eps in (.23,.10):
                for extra in (0,1,2):
                    for group in (False,True):
                        traces=[]
                        for space,lb in [('line_common',10),('arc',9)]:
                            runs,_=fixed_prefix(space,'staggered',n,lb+extra,eps,group,args.nodes)
                            traces.append([r[3] for r in runs])
                        size=min(map(len,traces))
                        rows.append(dict(n=n,epsilon=eps,extra=extra,group=group,matched=size,
                                         line_pruned=sum(traces[0][:size]),arc_pruned=sum(traces[1][:size]),
                                         line_total=len(traces[0]),arc_total=len(traces[1])))
        (args.out/'common_space.json').write_text(json.dumps(rows,indent=2)+'\n')
        return
    if args.children:
        rows=[paired_children(space,'staggered',n,T,eps,args.nodes)
              for space,n,T,eps in [('arc',6,9,.23),('arc',8,10,.23),('line',6,12,.10)]]
        (args.out/'children.json').write_text(json.dumps(rows,indent=2)+'\n')
        return
    # Earliest (tightest) makespans and their next level on both maps;
    # also include the eight-robot shear lower bound.
    specs=[(space,'staggered',n,T,eps) for space in ('line','arc') for n in (6,8)
           for T in ((10,11) if space=='line' else (9,10)) for eps in (.23,.10)]
    specs.extend((space,'shear',8,T,eps) for space,T in [('line',12),('arc',11)] for eps in (.23,.10))
    specs.extend((space,'gaps',8,T,.23) for space,T in [('line',10),('arc',9)])
    if args.next_horizon:
        specs=[(space,'staggered',n,T,eps) for space,T in [('line',12),('arc',11)]
               for n in (6,8) for eps in (.23,.10)]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows=list(pool.map(audit,[(args.out,*s,args.nodes) for s in specs]))
    (args.out/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':
    main()
