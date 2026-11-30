"""Attribute the observed four-car value gaps along the recorded online updates."""
import csv
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parents[2] / 'results/three_routes'
OUT = ROOT / 'compact_car_comparison'
NAMES = ['train_t', 'source', 'delta', 'cost', 'dh', 'df', 'actions', 'dx', 'dy',
         'before_out', 'after_out', 'edge_type']


def write(name, rows):
    with (OUT / name).open('w') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def positions(q, ref):
    q = np.asarray(q)
    return q[..., None, :2] + ref @ q[..., 2:].reshape(q.shape[:-1] + (2, 2)).swapaxes(-1, -2)


def outside(p):
    offset = np.maximum(np.maximum([5.5, 4.5] - p, p - [12.5, 9.5]), 0.)
    return int(np.count_nonzero(np.linalg.norm(offset, axis=-1) > .16))


def best_record(t, s, ref):
    a = min(s['actions'], key=lambda a: a['score'])
    q, z = np.asarray(s['source_q']), np.asarray(a['q'])
    return dict(zip(NAMES, (t, s['source'], s['union_delta'], a['cost'], a['h']-s['source_h'],
                a['correction']-s['source_correction'], len(s['actions']), *(z[:2]-q[:2]),
                outside(positions(q, ref)), outside(positions(z, ref)),
                'both' if a['active'] and a['tree'] else 'active' if a['active'] else 'tree')))


def read(mode):
    run = ROOT / f'compact_car_{mode}/rrt_affine/seed_0'
    with np.load(run / 'trajectory.npz') as z:
        ref, goal = z['centered_reference'], np.r_[z['goal_center'], np.eye(2).ravel()]
    return json.loads((run/'planning.json').read_bytes())['frontend_metadata'], ref, goal, run


def predict(params, x):
    w1, b1, w2, b2 = params
    h = np.tanh(x @ w1 + b1)
    return h @ w2 + b2


def gradients(params, x):
    w1, b1, w2, _ = params
    h = np.tanh(x @ w1 + b1)
    dh = (1-h*h)*w2
    return [x[:, :, None]*dh[:, None, :], dh, h, np.ones(len(x))]


def mlp():
    frames, ref, goal, _ = read('mlp')
    p = [np.random.default_rng(1729).normal(0., 1/np.sqrt(6), (6, 16)), np.zeros(16), np.zeros(16), np.array(0.)]
    q = np.asarray([frames[133]['tree'][j]['q'] for j in (12, 61)])
    pxy = positions(q, ref)
    scale = np.array([40.,40.,1.,1.,1.,1.])
    x = (q - goal) / scale
    nodes, weights = leggauss(6)
    records, cyclic = [], []
    for t, m in enumerate(frames[:133]):
        d = m['statistics']['history_decision']
        ss = [s for s in d['sources'] if s['skip'] is None]
        old = predict(p, x)
        if not ss:
            continue
        qs = np.asarray([s['source_q'] for s in ss]); xs = (qs - goal) / scale
        np.testing.assert_allclose(predict(p, xs), [s['source_correction'] for s in ss], atol=1e-9,rtol=0)
        delta = np.asarray([s['union_delta'] for s in ss])
        lr = .05/len(ss)
        each = [(a.T*(lr*delta)).T for a in gradients(p,xs)]
        step = [e.sum(axis=0) for e in each]
        # The individual source updates add in parameter space. Project each along
        # the actual full batch step, integrating the exact nonlinear gap gradient.
        impact = np.zeros(len(ss))
        for u,w in zip((nodes+1)/2, weights/2):
            mid = [a+u*b for a,b in zip(p,step)]
            for jac,e in zip(gradients(mid,x),each):
                impact += w*(e*(jac[0]-jac[1])).reshape(len(ss),-1).sum(axis=1)
        p = [a+b for a,b in zip(p,step)]
        new = predict(p,x)
        np.testing.assert_allclose(impact.sum(), (new[0]-new[1])-(old[0]-old[1]),rtol=0,atol=1e-11)
        cyclic.append(dict(t=t,after_gap=new[0]-new[1],delta_gap=impact.sum()))
        ds = np.linalg.norm(positions(qs,ref)[:,None]-pxy[None],axis=(2,3))/np.sqrt(len(ref))
        dc = np.linalg.norm(qs[:,None,:2]-q[None,:,:2],axis=2)
        for j,s in enumerate(ss):
            records.append(dict(**best_record(t,s,ref),d12=ds[j,0],d61=ds[j,1],center_near=dc[j].min(),
                                x=qs[j,0],y=qs[j,1],source_h=s['source_h'],source_f=s['source_correction'],
                                target=s['union_target'],impact=impact[j]))
    for i,j in enumerate((12,61)):
        c=next(c for c in frames[133]['statistics']['history_decision']['candidates'] if c['endpoint']==j)
        np.testing.assert_allclose(predict(p,x)[i],c['correction'],rtol=0,atol=1e-9)
    write('mlp_133_sources.csv',records);write('mlp_133_timeline.csv',cyclic)


def kernel():
    frames,ref,_,run=read('kernel')
    with np.load(run/'regions.npz') as z:
        coeff=z['coefficients'];offs=z['offsets'];per=int(z['regions_per_plan'])
    sources,srcxy,detail,rounds=[],[],[],[]
    for t,m in enumerate(frames[:174]):
        d=m['statistics']['history_decision']; cs={c['endpoint']:c for c in d['candidates']}
        if t>=100 and cs:
            tree=m['tree']; ids=[d['baseline_endpoint'],d['selected_endpoint']]
            xy=positions([tree[i]['q'] for i in ids],ref)
            p=np.asarray(srcxy); sdelta=np.array([s['delta'] for s in sources])
            kw=np.zeros((2,len(p)))
            for j in range(2):
                ds=np.linalg.norm(p-xy[j],axis=(1,2))/np.sqrt(len(ref))
                near=np.where(ds<.4)[0];ok=np.zeros((len(near),len(ref)),bool)
                for r in range(per*t,per*(t+1)):
                    block=coeff[offs[r]:offs[r+1]];h=block[:,:2];b=block[:,2]
                    ok |= (xy[j]@h.T <= b+1e-9).all(axis=-1)&(p[near]@h.T <= b+1e-9).all(axis=-1)
                ix=near[ok.all(axis=1)]
                kw[j,ix]=(1-ds[ix]/.4)**2
            preds=kw @ (.5*sdelta)
            np.testing.assert_allclose(preds,[cs[i]['correction'] for i in ids],rtol=0,atol=1e-9)
            root=positions(tree[0]['q'],ref)
            row=dict(t=t,raw=ids[0],winner=ids[1],raw_out=outside(xy[0]),win_out=outside(xy[1]),
                     raw_down=root[:,1].max()-xy[0,:,1].max(),win_down=root[:,1].max()-xy[1,:,1].max(),
                     raw_J=cs[ids[0]]['tree_cost'],win_J=cs[ids[1]]['tree_cost'],raw_H=cs[ids[0]]['h'],win_H=cs[ids[1]]['h'],
                     raw_f=preds[0],win_f=preds[1],raw_sources=np.count_nonzero(kw[0]),win_sources=np.count_nonzero(kw[1]))
            rounds.append(row)
            for i in np.flatnonzero((kw[0]!=0)|(kw[1]!=0)):
                weight=.5*(kw[0,i]-kw[1,i])
                detail.append(dict(eval_t=t,**sources[i],raw_weight=kw[0,i],win_weight=kw[1,i],
                                   contribution=weight*sdelta[i],cost_h=weight*(sources[i]['cost']+sources[i]['dh']),
                                   bootstrap=weight*sources[i]['df']))
        for s in d.get('sources',[]):
            if s['skip'] is None:
                sources.append(best_record(t,s,ref));srcxy.append(positions(s['source_q'],ref))
    write('kernel_opening_sources.csv',detail);write('kernel_opening_rounds.csv',rounds)


if __name__=='__main__':
    mlp()
    kernel()


def masked_replay():
    """Keep the logged search data; recompute each learner's own bootstrap targets."""
    frames, ref, goal, _ = read('mlp')
    endpoints=np.asarray([frames[133]['tree'][i]['q'] for i in (12,61)])
    anchor=positions(endpoints,ref)
    scale=np.array([40.,40.,1.,1.,1.,1.])
    initial=[np.random.default_rng(1729).normal(0.,1/np.sqrt(6),(6,16)),np.zeros(16),np.zeros(16),np.array(0.)]
    cases=[('all',0.)]+[(mode,rho) for rho in (.4,.8) for mode in ('near','far','far_edge')]
    nets={case:[v.copy() for v in initial] for case in cases}
    totals={case:0 for case in cases}
    for m in frames[:133]:
        ss=[s for s in m['statistics']['history_decision']['sources'] if s['skip'] is None]
        if not ss:
            continue
        q=np.asarray([s['source_q'] for s in ss]);h=np.array([s['source_h'] for s in ss])
        ds=np.linalg.norm(positions(q,ref)[:,None]-anchor[None],axis=(2,3)).min(axis=1)/np.sqrt(len(ref))
        x=(q-goal)/scale
        actions=[a for s in ss for a in s['actions']]
        z=np.array([a['q'] for a in actions]);xz=(z-goal)/scale
        dz=np.linalg.norm(positions(z,ref)[:,None]-anchor[None],axis=(2,3)).min(axis=1)/np.sqrt(len(ref))
        starts=np.r_[0,np.cumsum([len(s['actions']) for s in ss])[:-1]]
        ch=np.array([a['cost']+a['h'] for a in actions])
        for case,p in nets.items():
            mode,rho=case
            mask=np.ones(len(ss),bool) if mode=='all' else ds<=rho if mode=='near' else ds>rho
            if mode=='far_edge':
                mask &= np.minimum.reduceat(dz,starts)>rho
            totals[case]+=mask.sum()
            f=predict(p,xz);f[np.all(z==goal,axis=1)]=0.
            delta=np.minimum.reduceat(ch+f,starts)-h-predict(p,x)
            step=[(g.T*(delta*mask*.05/len(ss))).T.sum(axis=0) for g in gradients(p,x)]
            nets[case]=[a+b for a,b in zip(p,step)]
    report=[]
    for (mode,rho),p in nets.items():
        a,b=predict(p,(endpoints-goal)/scale)
        report.append(dict(mode=mode,rho=rho,sources=totals[mode,rho],gap=a-b,f12=a,f61=b))
    write('mlp_133_masked_replay.csv',report)


if __name__=='__main__':
    masked_replay()
