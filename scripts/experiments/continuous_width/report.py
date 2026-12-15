"""Build the comparison tables, trajectory figures and independent geometry checks."""
import argparse
from pathlib import Path
from shutil import copyfile
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely.geometry import Point, Polygon

from .benchmark import OUT
from .cases import CFG, cases

COLORS={'continuous':'#006858','reset':'#bf5814','no_diagonal':'#68469b'}
LABELS={'continuous':'Continuous width','reset':'Discrete reset','no_diagonal':'Without diagonal damping'}


def trace(raw, regime, case, method):
    with np.load(raw/'raw'/f'{regime}__{case}__{method}.npz') as f:
        return dict(zip(f['columns'], f['trajectory'].T))


def draw_paths(raw, dest, case):
    fig,axes=plt.subplots(1,2,figsize=(10,5),layout='constrained')
    for ax in axes:
        for body in case.bodies:
            for offset,color in [(CFG.a,'#e5e5df'),(0,'#b5b7b0')]:
                pts=np.asarray(body.outline(offset))
                ax.fill(*pts.T,color=color)
        for method in COLORS:
            d=trace(raw,'ideal',case.name,method)
            ax.plot(d['x'],d['y'],color=COLORS[method],label=LABELS[method],
                    ls='--' if method=='no_diagonal' else '-',lw=2)
            if method=='no_diagonal':
                ax.plot(d['x'][-1],d['y'][-1],'x',color=COLORS[method],ms=9)
        ax.plot(*case.initial[:2],'ko',ms=4)
        ax.plot(*case.goal,'k*',ms=10)
        ax.set_aspect('equal');ax.set(xlabel='x (m)',ylabel='y (m)')
    axes[0].set_title('Full trajectories');axes[0].legend(loc='lower left',fontsize=8)
    axes[1].set(xlim=(-1.55,-.95),ylim=(-1.70,-.80),title='8 cm throat (inflated obstacles)')
    fig.savefig(dest/'gap_008_paths.png',dpi=180);plt.close(fig)

    names=['gap_008','gap_032','gap_130']
    fig,axes=plt.subplots(3,len(names),figsize=(12,7),sharex='col',layout='constrained')
    for j,name in enumerate(names):
        d=trace(raw,'ideal',name,'continuous')
        mask=d['lock']>=0
        t=d['time'][mask]
        axes[0,j].set_title(f'{int(name[-3:])} cm throat')
        for field,label in [('zone_width','Allowed outer width'),('locked_d','Actual clearance')]:
            axes[0,j].plot(t,d[field][mask],label=label)
        axes[1,j].plot(t,d['nu'][mask],color='#006858')
        axes[2,j].plot(t,d['closing_force'][mask],color='#bf5814')
        for ax in axes[:,j]:
            ax.grid(alpha=.2)
        axes[2,j].set_xlabel('Time in active mode (s)')
    axes[0,0].legend(fontsize=8)
    for ax,title in zip(axes[:,0],('Clearance (m)','Forward tangent speed (m/s)','Added inward force (N)')):
        ax.set_ylabel(title)
    fig.savefig(dest/'width_and_progress.png',dpi=165);plt.close(fig)


def audit(raw, metrics, visits, lookup):
    geo_checks=0
    err=power_error=gap_error=0.
    for row in metrics[metrics.method.eq('continuous') & metrics.regime.isin(['ideal','fine'])].itertuples():
        c=lookup[row.case]
        d=trace(raw,row.regime,row.case,row.method)
        assert row.status=='arrived' and row.resets==0 and row.visits==row.exits<=row.count_bound
        assert np.hypot(d['x'][-1]-c.goal[0],d['y'][-1]-c.goal[1])<=CFG.pos_tol+1e-9
        assert np.hypot(d['vx'][-1],d['vy'][-1])<=CFG.vel_tol+1e-9
        polys=[Polygon(b.outline(0,3200)) for b in c.bodies]
        locked=np.flatnonzero(d['lock']>=0)
        ids=set(np.linspace(0,len(d['time'])-1,21,dtype=int))|{np.argmin(d['nearest_d'])}
        if len(locked):
            ids.add(locked[np.argmin(d['q'][locked])])
            ids.update(locked[::max(1,len(locked)//23)])
        for k in ids:
            x,y=d['x'][k],d['y'][k]
            ds=[poly.distance(Point(x,y))-CFG.a for poly in polys]
            err=max(err,abs(min(ds)-d['nearest_d'][k]))
            geo_checks+=1
            i=int(d['lock'][k])
            if i<0:
                continue
            s=min([3*CFG.rho,np.hypot(x-c.goal[0],y-c.goal[1])]+ds[:i]+ds[i+1:])
            gap_error=max(gap_error,abs(s-2*ds[i]-d['q'][k]))
            r=c.bodies[i].read(x,y,CFG.a,i)
            n=np.array([r.nx,r.ny]); t=np.array([-r.ny,r.nx])
            v=np.array([d['vx'][k],d['vy'][k]])
            w=n@v
            original=(-CFG.kd*v+d['sigma'][k]*CFG.kd*d['va'][k]*t+
                      CFG.gain*(max(0.,1/r.d-1/CFG.rho)*max(0.,-w)-
                       max(0.,1/(CFG.rho-r.d)-1/CFG.rho)*max(0.,w))*n)
            work=(np.array([d['fx'][k],d['fy'][k]])-original)@v
            power_error=max(power_error,abs(work-d['diagonal_power'][k]))
    a=visits[visits.method.eq('continuous') & visits.regime.isin(['ideal','fine'])]
    assert a.min_q.min()>0 and a.min_d.min()>0 and a.min_outer.min()>0
    assert a.turns.max()<1 and a.backward_rad.max()<1e-8 and a.min_nu.min()>=-1e-9
    assert a.speed_excess.max()<1e-8 and a.exit_geom.min()>-1e-8 and a.energy_slack.min()>-1e-8
    return dict(geometry_samples=geo_checks,max_distance_discrepancy_m=err,
                max_q_discrepancy_m=gap_error,max_added_power_discrepancy_W=power_error)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--dest',type=Path,help='Report directory (defaults to --out)')
    args=p.parse_args()
    args.dest=args.dest or args.out
    if args.dest.resolve()!=args.out.resolve():
        args.dest.mkdir(parents=True,exist_ok=True)
        for file in ('metrics.csv','visits.csv','resets.csv','cases.json'):
            copyfile(args.out/file,args.dest/file)
    metrics=pd.read_csv(args.out/'metrics.csv')
    visits=pd.read_csv(args.out/'visits.csv')
    lookup={c.name:c for _,c in cases()}
    draw_paths(args.out,args.dest,lookup['gap_008'])
    result=audit(args.out,metrics,visits,lookup)
    (args.dest/'audit.json').write_text(json.dumps(result,indent=2))
    comparison=metrics[metrics.regime.isin(['ideal','hold5'])].copy()
    comparison['arrived']=comparison.status.eq('arrived')
    comparison['arrival_time']=comparison.time.where(comparison.arrived)
    comparison.groupby(['regime','family','method']).agg(
        cases=('case','size'),arrivals=('arrived','sum'),visits=('visits','sum'),
        normal_exits=('exits','sum'),resets=('resets','sum'),throat_crossings=('pass_throat','sum'),
        median_time_among_arrivals_s=('arrival_time','median')).to_csv(args.dest/'summary.csv')


if __name__=='__main__':
    main()
