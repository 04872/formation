"""Exact integer four-member witnesses for departures from uniform translation on the 5-robot grid."""
from collections import deque
from itertools import combinations, product
from pathlib import Path
import json
import numpy as np
from formation.bary_prune.cases import random_case


def main():
    case=random_case(n=5,seed=0,density=5)
    template=np.rint(case.template*20).astype(int)
    assert np.allclose(template,case.template*20)
    actions=np.array([[0,0],[1,0],[-1,0],[0,1],[0,-1]])
    ids=np.array(list(product(range(5),repeat=5)))
    moves=actions[ids]
    nonuniform=np.any(ids!=ids[:,:1],axis=1)
    def area(v):
        (x,y),(X,Y)=v[1:]-v[0]
        return x*Y-y*X
    bound=np.zeros(len(ids))
    excluded=np.zeros(len(ids),bool)
    for four in combinations(range(5),4):
        subset=template[list(four)]
        coeff=np.array([(-1)**i * area(np.delete(subset,i,axis=0)) for i in range(4)])
        assert np.array_equal(coeff@subset,[0,0]) and not coeff.sum()
        discrepancy=coeff @ moves[:,list(four),:]
        squared=np.sum(discrepancy**2,axis=1)
        den=np.sum(abs(coeff))
        # epsilon = 1/20. All numbers in this comparison are integers.
        excluded |= 400*squared > den**2
        bound=np.maximum(bound,np.sqrt(squared)/den)
    assert np.array_equal(nonuniform,excluded)
    cases=[]
    for density,seed in product((5,14),range(8)):
        case=random_case(n=5,density=density,seed=seed)
        assert len(set(case.start))==len(set(case.goal))==1
        dist={case.start[0]:0}
        queue=deque(dist)
        while queue:
            u=queue.popleft()
            joint=set.intersection(*(set(graph[u]) for graph in case.neighbors))
            for v in joint:
                if v not in dist:
                    dist[v]=dist[u]+1
                    queue.append(v)
        cases.append(dict(density=density,seed=seed,reachable=len(dist),optimal_T=dist.get(case.goal[0])))
    result=dict(checked=len(ids),nonuniform_excluded=int(np.sum(excluded)),
                smallest_nonuniform_circuit_bound_m=float(min(bound[nonuniform])),cases=cases)
    print(json.dumps(result))
    (Path('results/bary_prune')/'grid_mobility.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
