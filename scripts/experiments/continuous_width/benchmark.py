"""Run the matched continuous-width study from actual initial states to termination."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import combinations
import json
from pathlib import Path
from math import atan2, hypot, pi

import numpy as np
from .cases import CFG, cases, lower_gap
from .controller import FIELDS, WidthRun
from ..dissipative_nav.feedback import support

OUT=Path('results/continuous_width')
METHODS=('continuous','no_diagonal','fixed','oracle','reset')


def geometry(c):
    gap=min((lower_gap(a,b) for a,b in combinations(c.bodies,2)),default=float('inf'))
    rg=min(b.read(*c.goal,CFG.a,i).d for i,b in enumerate(c.bodies))
    start=min(b.read(*c.initial[:2],CFG.a,i).d for i,b in enumerate(c.bodies))
    assert gap>0 and rg>0 and start>0
    return gap,rg


def summarize(kind, run, regime, matrix):
    data=dict(zip(FIELDS,matrix.T))
    case=run.case
    t=data['time']
    gap,rg=geometry(case)
    lock=data['lock']
    visits=[]
    for ev in run.events:
        i=ev['index']
        stop=ev.get('exit_s',ev.get('abort_s',t[-1]))
        select=(lock==i)&(t>=ev['enter_s'])&(t<=stop)
        xs=list(data['projection_x'][select])
        ys=list(data['projection_y'][select])
        ss=list(data['nu'][select])
        d=list(data['locked_d'][select])
        q=list(data['q'][select])
        speeds=list(np.hypot(data['vx'][select],data['vy'][select]))
        b=case.bodies[i]
        # Sampled switches record the post-switch command. Add the unchanged
        # terminal position and velocity to the old episode as well.
        end=matrix[np.searchsorted(t,stop)]
        r=b.read(end[1],end[2],CFG.a,i)
        rho=float(data['rho'][select][0])
        scale=min([3*rho,hypot(end[1]-case.goal[0],end[2]-case.goal[1])]+
                  [other.d for other in run.scene(end[1:5]) if other.index!=i])
        xs.append(r.cx)
        ys.append(r.cy)
        ss.append(ev['sigma']*(-end[3]*r.ny+end[4]*r.nx))
        d.append(r.d)
        q.append(scale-2*r.d)
        speeds.append(hypot(end[3],end[4]))
        angles=np.unwrap(np.arctan2(np.asarray(ys)-b.y,np.asarray(xs)-b.x))
        steps=np.diff(angles)*ev['sigma']
        # Polar angle about an interior point is an increasing traversal
        # coordinate, including on a straight side. A full turn is exactly 2 pi.
        visits.append(dict(**ev,end=stop,duration=stop-ev['enter_s'],min_d=min(d),min_q=min(q),
                           min_outer=min(data['rho'][select])-max(d),
                           positive_power_peak=max(0.,max(data['diagonal_power'][select])),
                           min_nu=min(ss),speed_excess=max(speeds)-ev['va'],
                           turns=sum(steps)/(2*pi),backward_rad=-sum(steps[steps<0]),
                           energy_slack=ev['Uin']-ev['Vout']-ev['B']/4 if 'Vout' in ev else None,
                           exit_geom=support(case.goal,r)-r.d if 'exit_s' in ev else None,
                           diagonal_peak=max(data['closing_force'][select])))
    active=lock>=0
    imp=np.sum(.5*(data['closing_force'][1:]+data['closing_force'][:-1])*
               np.diff(t),where=active[1:] & active[:-1])
    # Count genuine passages across the pinch throat strictly between both
    # inflated surfaces, not deflections around the exterior.
    gate=None
    if kind in ('gap_sweep','two_pins','random_pinch'):
        pin=case.bodies[1]
        throat=pin.y
        lo=pin.x+pin.rx+CFG.a
        hi=case.bodies[0].x-case.bodies[0].rx-CFG.a
        cross=np.flatnonzero((data['y'][:-1]-throat)*(data['y'][1:]-throat)<0)
        gate=any(lo < data['x'][j]+(throat-data['y'][j])/(data['y'][j+1]-data['y'][j])*
                 (data['x'][j+1]-data['x'][j]) < hi for j in cross)
    summary=dict(family=kind,case=case.name,regime=regime,method=run.method,status=run.status,
                 time=t[-1],min_d=min(data['nearest_d']),visits=len(visits),
                 exits=sum('exit_s' in v for v in visits),aborts=sum('abort_s' in v for v in visits),
                 resets=len(run.resets),width_final=run.cfg.rho,pass_throat=gate,
                 count_bound=int(4*data['energy'][0]/(CFG.kp*CFG.a*rg)),
                 q_min=min((v['min_q'] for v in visits),default=None),
                 impulse=imp,q_violated=any(v['min_q']<=0 for v in visits),
                 accel_peak=max(np.hypot(data['fx'],data['fy']))/CFG.mass,
                 gap_lower=None if not np.isfinite(gap) else gap,goal_clearance=rg)
    return summary,visits


def one(job):
    out,kind,c,m,regime=job
    gap,rg=geometry(c)
    cfg=replace(CFG,rho=min(CFG.rho,.45*gap,.9*rg)) if m=='oracle' else CFG
    run=WidthRun(c,cfg,m)
    if regime=='ideal':
        run.ideal()
    elif regime=='fine':
        run.ideal(max_step=.025,rtol=2e-9)
    elif regime=='cap':
        run.ideal(capped=True)
    else:
        run.sampled(.005 if regime=='hold5' else .001)
    a=np.asarray(run.trace)
    row,visits=summarize(kind,run,regime,a)
    name=f'{regime}__{c.name}__{m}'
    np.savez_compressed(out/'raw'/f'{name}.npz',trajectory=a,columns=FIELDS)
    (out/'runs'/f'{name}.json').write_text(json.dumps(dict(run=row,visits=visits,resets=run.resets),
                                             default=lambda v:v.item(),allow_nan=False))
    return name,run.status


def write_csv(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--stage',choices=('main','refine'),default='main')
    args=p.parse_args()
    for name in ('raw','runs'):
        (args.out/name).mkdir(parents=True,exist_ok=True)
    jobs=[]
    for kind,c in cases():
        for m in METHODS:
            if args.stage=='main':
                regimes=['ideal','hold5']
            else:
                def outcome(r):
                    return json.loads((args.out/'runs'/f'{r}__{c.name}__{m}.json').read_text())['run']
                regimes=[]
                if m=='continuous' or outcome('ideal')['status']!='arrived':
                    regimes.append('fine')
                if outcome('hold5')['status']!='arrived':
                    regimes+=['hold1','cap']
            jobs.extend((args.out,kind,c,m,r) for r in regimes)
    with ProcessPoolExecutor(args.workers) as pool:
        for name,status in pool.map(one,jobs):
            print(name,status,flush=True)
    rows=[]; visits=[]; resets=[]
    for f in sorted((args.out/'runs').glob('*.json')):
        j=json.loads(f.read_text())
        row=j['run']
        prefix={k:row[k] for k in ('family','case','method','regime')}
        rows.append(row)
        visits.extend(dict(**prefix,visit=i,**v) for i,v in enumerate(j['visits'],1))
        resets.extend(dict(**prefix,time=t,old=w,new=z) for t,w,z in j['resets'])
    write_csv(args.out/'metrics.csv',rows)
    write_csv(args.out/'visits.csv',visits)
    write_csv(args.out/'resets.csv',resets)
    (args.out/'cases.json').write_text(json.dumps(dict(config=asdict(CFG),cases=[
        dict(family=k,**asdict(c)) for k,c in cases()]),indent=2))


if __name__=='__main__':
    main()
