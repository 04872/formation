"""Necessary affine consistency at one time layer of independent roadmaps."""
from dataclasses import dataclass
from itertools import combinations
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class TriangleBasis:
    indices: tuple
    other: tuple
    lambdas: np.ndarray
    kappa: float


def prepare(template):
    r = np.asarray(template, dtype=float)
    r = r-r[0]
    scale = np.max(np.abs(r))
    if scale == 0:
        raise ValueError("a noncollinear template is required")
    r = r/scale
    def double_area(triple):
        a,b,c=triple
        u,v = r[b]-r[a],r[c]-r[a]
        return abs(u[0]*v[1]-u[1]*v[0])
    basis = max(combinations(range(len(r)),3),key=double_area)
    if double_area(basis) <= 1.e-12:
        raise ValueError("noncollinear and numerically resolvable template required")
    design=np.vstack([r.T,np.ones(len(r))])
    weights=np.linalg.solve(design[:,basis],design).T
    other=tuple(i for i in range(len(r)) if i not in basis)
    return TriangleBasis(basis,other,weights,1.+np.max(np.sum(abs(weights),axis=1)))


def rejected(prepared, position_sets, epsilon, *, deadline=None, on_batch=None):
    """Decide D > kappa*epsilon; timeout during enumeration is inconclusive."""
    if any(len(row)==0 for row in position_sets):
        return True
    if not prepared.other:
        return False
    a,b,c=(position_sets[i] for i in prepared.indices)
    weights=prepared.lambdas
    trees={i:cKDTree(position_sets[i]) for i in prepared.other if len(position_sets[i])>16}
    # Guard at the distance scale of this layer. Exact threshold equality must pass.
    scale=max(1.,max(abs(x).max() for x in position_sets))
    threshold=prepared.kappa*epsilon + 1.e-11*scale
    count=len(a)*len(b)*len(c)
    for start in range(0,count,128):
        if deadline is not None and perf_counter()>=deadline:
            return False
        ids=np.arange(start,min(start+128,count))
        if on_batch is not None:
            on_batch(len(ids))
        ab,ic=np.divmod(ids,len(c))
        ia,ib=np.divmod(ab,len(b))
        triples=np.stack([a[ia],b[ib],c[ic]],axis=1)
        for i in prepared.other:
            pred=weights[i] @ triples
            if i in trees:
                keep = trees[i].query(pred)[0]<=threshold
            else:
                diff=pred[:,None,:]-position_sets[i]
                keep=np.any(np.sum(diff*diff,axis=2)<=threshold**2,axis=1)
            triples=triples[keep]
            if not len(triples):
                break
        if len(triples):
            return False
    return True
