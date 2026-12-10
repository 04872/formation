"""Run matched feedback policies on every map and save the actual closed loops."""
import argparse
import csv
import json
from math import hypot, log, pi
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
from .cases import Config, geometry_audit, maps
from .feedback import METHODS
from .simulate import COLUMNS, Run

DEFAULT_OUT=Path('results/bilateral_navigation')
REGIMES={'ideal':None,'sample5':.005,'sample1':.001}


def statistics(run, regime):
    a=np.asarray(run.trace)
    f=dict(zip(COLUMNS,a.T))
    cfg=run.cfg
    t=f['time']
    dt=np.diff(t)
    speed=np.hypot(f['vx'],f['vy'])
    accel=np.hypot(f['fx'],f['fy'])/cfg.mass
    active=f['lock']>=0
    # Switch states are logged twice in the ideal traces and once per command
    # in sampled traces. Include the exit state for the preceding sampled mode.
    episodes=[]
    for e in run.events:
        section=active & (t>=e['enter_s']) & (t<=e.get('exit_s',t[-1])) & (f['lock']==e['index'])
        d=list(f['locked_d'][section])
        nu=list(f['nu'][section])
        peak=max(speed[section])
        if 'exit_s' in e:
            end=np.searchsorted(t,e['exit_s'])
            state=a[end,1:5]
            r=run.case.bodies[e['index']].read(*state[:2],cfg.a,e['index'])
            d.append(r.d)
            nu.append(e['sigma']*(-state[2]*r.ny+state[3]*r.nx))
            peak=max(peak,speed[end])
        lower,upper=min(d),cfg.rho-max(d)
        body=run.case.bodies[e['index']]
        # A disk offset bounds curvature by 1/a. Perimeter of a convex body
        # is monotone under inclusion; use the enclosing disk for an upper bound.
        kmax=1/cfg.a
        c=cfg.kd/cfg.mass+kmax*e['va']
        t0=log(2)/c
        nu_floor=cfg.kd*e['va']/(2*cfg.mass*c)
        later=section & (t>=e['enter_s']+t0)
        rg=body.read(*run.case.goal,cfg.a,e['index']).d
        circumference=2*pi*(hypot(*body.extents())+cfg.a)
        distance=np.hypot(f['x'][section]-run.case.goal[0],f['y'][section]-run.case.goal[1])
        episodes.append(dict(**e,goal_to_body_m=rg,local_B_slack=e['B']-cfg.kp*cfg.a*rg,
                             nu_floor_after_t0=nu_floor,t0_s=t0,
                             nu_floor_slack=float(min(f['nu'][later])-nu_floor) if later.any() else None,
                             circ_upper_s=t0+circumference*(1+kmax*cfg.rho)/nu_floor,
                             temporary_retreat_m=float(max(distance)-distance[0]),duration_s=e.get('exit_s',t[-1])-e['enter_s'],
                             min_d=lower,min_outer=upper,min_nu=min(nu),max_speed=peak,
                             speed_excess=peak-e['va'],in_band=lower>0 and upper>0,
                             energy_slack=e['Vin']-e['Vout']-e['B']/4 if 'exit_s' in e else None,
                             exit_slack=e['Uin']-e['Vout']-e['B']/4 if 'exit_s' in e else None))
    length=float(np.sum(.5*(speed[:-1]+speed[1:])*dt))
    power=accel**2
    effort=float(np.sum(dt*(.5*(power[:-1]+power[1:]) if regime.startswith('ideal') else power[:-1])))
    mind=float(min(f['nearest_d']))
    gate=None
    if run.case.gate:
        xg,lo,hi=run.case.gate
        crossed=np.flatnonzero((f['x'][:-1]<xg)&(f['x'][1:]>=xg))
        gate=any(lo < f['y'][i]+(xg-f['x'][i])*(f['y'][i+1]-f['y'][i])/
                 (f['x'][i+1]-f['x'][i]) < hi for i in crossed)
    safe=run.status=='arrived' and mind>0
    gate_slack=None
    if run.method in ('normal','daf'):
        # In the ideal system V cannot increase; a positive margin at a
        # separating cross section proves that the goal is unreachable.
        for b in run.case.bodies:
            xg,yg=run.case.goal
            sections=[(b.x,b.extents()[1]+cfg.a)]
            if b.half_flat:
                sections.append((b.x-b.rx-cfg.a,b.half_flat))
            for cut,half_height in sections:
                if run.case.initial[0]<cut<xg and abs(yg-b.y)<half_height:
                    gate_u=.5*cfg.kp*((xg-cut)**2+(half_height-abs(yg-b.y))**2)
                    left=f['x']<cut
                    if np.any(left):
                        margin=float(gate_u-min(f['energy'][left]))
                        gate_slack=margin if gate_slack is None else max(gate_slack,margin)
    indices=[e['index'] for e in episodes]
    return dict(case=run.case.name,method=run.method,regime=regime,status=run.status,
                safe_arrival=safe,physical_contact=mind+cfg.margin<=0,safety_violation=mind<=0,
                timeout=run.status=='timeout',end_s=t[-1],arrival_s=t[-1] if safe else None,
                path_m=length,min_physical_m=mind+cfg.margin,min_d_m=mind,
                final_goal_m=float(np.hypot(f['x'][-1]-run.case.goal[0],f['y'][-1]-run.case.goal[1])),
                final_speed=speed[-1],peak_speed=float(max(speed)),peak_accel=float(max(accel)),
                peak_demand=float(max(f['raw_accel'])),sat_fraction=float(np.sum(dt*f['saturated'][:-1])/t[-1]),
                accel_squared_integral=effort,feedback_us=run.control_ns/run.control_calls/1000,
                sensed_feedback_us=run.cycle_ns/run.control_calls/1000,
                active_count=len(indices),completed=sum('exit_s' in e for e in episodes),
                repeat_visits=len(indices)-len(set(indices)),
                count_bound=int(np.floor(4*f['energy'][0]/(cfg.kp*cfg.a*cfg.rho))),
                band_breach=any(not e['in_band'] for e in episodes),gate_pass=gate,
                overlap_samples=int(sum(f['within_d0']>=2)),basin_energy_slack=gate_slack,
                normal_energy_rise=float(max([0.,*np.diff(f['energy'])[(~active[:-1]) & (~active[1:])]]))
    ),episodes


def one(job):
    out,case,method,regime=job
    run=Run(case,Config(),method)
    if regime.startswith('ideal'):
        if regime=='ideal_fine':
            run.ideal(max_step=.025,rtol=2e-9)
        else:
            run.ideal(capped=regime=='ideal_cap')
    else:
        run.sampled(REGIMES[regime])
    run.timing(capped=regime.startswith('sample') or regime=='ideal_cap')
    row,episodes=statistics(run,regime)
    key=f'{regime}__{case.name}__{method}'
    np.savez_compressed(out/'traces'/(key+'.npz'),trajectory=np.asarray(run.trace),columns=COLUMNS)
    (out/'runs'/(key+'.json')).write_text(json.dumps(dict(metrics=row,episodes=episodes),
                                                     default=lambda v:v.item(),allow_nan=False))
    return key,run.status


def table(path,rows):
    if not rows:
        return
    columns=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,columns,lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DEFAULT_OUT)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--stage',choices=['main','refine'],default='main')
    args=p.parse_args()
    out=args.out
    for sub in ('runs','traces'):
        (out/sub).mkdir(parents=True,exist_ok=True)
    cases=maps()
    cfg=Config()
    manifest=dict(parameters=asdict(cfg),cases=[geometry_audit(c,cfg) for c in cases],
                  columns=COLUMNS)
    (out/'cases.json').write_text(json.dumps(manifest,indent=2))
    jobs=[]
    for c in cases:
        for m in METHODS:
            if args.stage=='main':
                jobs.extend((out,c,m,r) for r in ('ideal','sample5'))
                continue
            data=json.loads((out/'runs'/f'sample5__{c.name}__{m}.json').read_text())['metrics']
            if not data['safe_arrival'] or data['band_breach'] or c.name in ('ellipse_low','near_inward'):
                jobs.append((out,c,m,'sample1'))
                jobs.append((out,c,m,'ideal_cap'))
            ideal=json.loads((out/'runs'/f'ideal__{c.name}__{m}.json').read_text())['metrics']
            if not ideal['safe_arrival'] or c.name in ('ellipse_low','backside','flat_face','near_inward','forest_12','two_faces','short_budget'):
                jobs.append((out,c,m,'ideal_fine'))
    with ProcessPoolExecutor(args.workers) as pool:
        for key,status in pool.map(one,jobs):
            print(key,status,flush=True)
    rows=[]
    episodes=[]
    for file in sorted((out/'runs').glob('*.json')):
        data=json.loads(file.read_text())
        r=data['metrics']
        rows.append(r)
        for k,e in enumerate(data['episodes'],1):
            episodes.append(dict(case=r['case'],method=r['method'],regime=r['regime'],visit=k,**e))
    table(out/'metrics.csv',rows)
    table(out/'episodes.csv',episodes)


if __name__=='__main__':
    main()
