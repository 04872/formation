"""Export tables, figures and lossless, column-major raw trajectories for publication."""
import argparse
import io
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .benchmark import DEFAULT_OUT
from .cases import Config, maps
from .simulate import COLUMNS

EVIDENCE = Path('method/实验依据/双侧耗散反馈导航')
BLUE, ORANGE, GRAY = '#165b83','#bf571e','#78818a'


def decorate(ax,case,cfg):
    for b in case.bodies:
        q=np.asarray(b.outline(cfg.a))
        ax.fill(*q.T,color='#e4e9e9',zorder=0)
        q=np.asarray(b.outline(0.))
        ax.fill(*q.T,color='#879495',zorder=0)
    if case.gate:
        x,lo,hi=case.gate
        ax.plot([x,x],[lo,hi],':',color='black',lw=1)
    ax.plot(*case.initial[:2],'o',mfc='white',mec='black',ms=4,zorder=4)
    ax.plot(*case.goal,'*',color='#772752',ms=10,zorder=4)
    ax.set_aspect('equal',adjustable='datalim')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')


def make_figures(root,dest,metrics,episodes):
    cfg=Config()
    cases={c.name:c for c in maps()}
    def trace(case,method='full',regime='ideal'):
        with np.load(root/'traces'/f'{regime}__{case}__{method}.npz') as data:
            return dict(zip(COLUMNS,data['trajectory'].T))
    fig,axs=plt.subplots(3,3,figsize=(12.5,9.8),layout='constrained')
    selection=['ellipse_high','ellipse_low','flat_face','backside','two_faces','short_budget',
               'staggered','narrow','forest_12']
    for ax,name in zip(axs.flat,selection):
        case=cases[name]
        decorate(ax,case,cfg)
        d=trace(name,'daf')
        ax.plot(d['x'],d['y'],'--',lw=1.25,color=GRAY)
        if not metrics.query("regime=='ideal' and method=='daf' and case==@name").iloc[0].safe_arrival:
            ax.plot(d['x'][-1],d['y'][-1],'x',color='black',ms=6)
        d=trace(name)
        active=d['lock']>=0
        for sel,color in ((~active,BLUE),(active,ORANGE)):
            ax.plot(np.where(sel,d['x'],np.nan),np.where(sel,d['y'],np.nan),color=color,lw=1.9)
        ax.set_title(name.replace('_',' '))
    fig.legend(handles=[Line2D([],[],color=BLUE,label='full: normal'),
                        Line2D([],[],color=ORANGE,label='full: active'),
                        Line2D([],[],color=GRAY,ls='--',label='DAF'),
                        Line2D([],[],marker='x',ls='',color='black',label='DAF resolution stop')],
               loc='outside upper center',ncol=4,frameon=False)
    fig.savefig(dest/'closed_loops.png',dpi=155)
    plt.close(fig)
    d=trace('two_faces')
    fig,axs=plt.subplots(3,1,figsize=(9,7.2),sharex=True,layout='constrained')
    eps=episodes.query("regime=='ideal' and method=='full' and case=='two_faces'")
    for ax in axs:
        for e in eps.itertuples():
            ax.axvspan(e.enter_s,e.exit_s,color=ORANGE,alpha=.13)
        ax.grid(True,alpha=.2)
    axs[0].plot(d['time'],d['energy'],color=BLUE,label='mechanical energy')
    for j,e in enumerate(eps.itertuples()):
        axs[0].hlines(e.Uin-e.B/4,e.enter_s,e.exit_s,color=ORANGE,ls='--',
                      label='exit ceiling' if j==0 else None)
    axs[0].set_ylabel('Energy (J)')
    axs[1].plot(d['time'],d['locked_d'],color=BLUE,label='locked-body clearance')
    axs[1].axhline(cfg.rho,color=ORANGE,ls='--',label='outer limit')
    axs[1].axhline(0,color='black',lw=.8)
    axs[1].set_ylabel('Distance (m)')
    axs[2].plot(d['time'],d['nu'],color=BLUE,label='signed tangential speed')
    axs[2].plot(d['time'],np.where(d['lock']>=0,np.hypot(d['vx'],d['vy']),np.nan),
                color=GRAY,ls=':',label='speed')
    axs[2].plot(d['time'],d['va'],color=ORANGE,ls='--',label='entry speed limit')
    axs[2].set_ylabel('Speed (m/s)')
    axs[2].set_xlabel('Time (s)')
    for ax in axs:
        ax.legend(fontsize=9)
    fig.savefig(dest/'active_episodes.png',dpi=155)
    plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(13.6,4),layout='constrained')
    for ax,name in zip(axs[:2],['backside','short_budget']):
        decorate(ax,cases[name],cfg)
        for m,color,ls in [('no_outer',GRAY,'--'),('fixed','#577c44',':'),('full',BLUE,'-')]:
            d=trace(name,m)
            ax.plot(d['x'],d['y'],label=m,color=color,ls=ls,lw=1.6)
        ax.set_title(name.replace('_',' '))
        ax.legend(fontsize=8)
    ax=axs[-1]
    for regime,col,style in [('ideal',BLUE,'-'),('sample5',ORANGE,'-'),('sample1','#577c44',':'),
                             ('ideal_cap',GRAY,'--')]:
        d=trace('near_inward','full',regime)
        ax.plot(d['time'],d['nearest_d'],label=regime,color=col,ls=style)
    ax.set(xlim=(0,.14),ylim=(-.012,.102),xlabel='Time (s)',ylabel='Safety clearance (m)',
           title='Inward launch, same initial state')
    ax.axhline(0,color='black',lw=.8)
    ax.legend(fontsize=8)
    fig.savefig(dest/'ablation_and_braking.png',dpi=155)
    plt.close(fig)


def export(root,dest):
    dest.mkdir(parents=True,exist_ok=True)
    for name in ('cases.json','metrics.csv','episodes.csv'):
        shutil.copyfile(root/name,dest/name)
    m=pd.read_csv(root/'metrics.csv')
    e=pd.read_csv(root/'episodes.csv')
    main=m[m.regime.isin(['ideal','sample5'])]
    rows=[]
    for (regime,method),g in main.groupby(['regime','method']):
        ok=g[g.safe_arrival]
        visits=e[(e.regime==regime)&(e.method==method)]
        outer_count=visits.loc[visits.min_outer<=0,'case'].nunique()
        rows.append(dict(regime=regime,method=method,runs=len(g),arrived=len(ok),
                         physical_contacts=g.physical_contact.sum(),safety_violations=g.safety_violation.sum(),
                         timeout=g.timeout.sum(),resolution_stops=(g.status=='resolution_limit').sum(),
                         outer_breaches=outer_count,arrived_fraction=len(ok)/len(g),
                         physical_contact_fraction=g.physical_contact.mean(),
                         safety_violation_fraction=g.safety_violation.mean(),timeout_fraction=g.timeout.mean(),
                         mean_arrival_s=ok.arrival_s.mean(),mean_success_path_m=ok.path_m.mean(),
                         min_physical_m=g.min_physical_m.min(),min_safe_m=g.min_d_m.min(),
                         max_applied_accel=g.peak_accel.max(),mean_hold_sat_fraction=g.sat_fraction.mean(),
                         mean_recorded_control_intensity=g.accel_squared_integral.mean(),
                         median_feedback_us=g.feedback_us.median(),median_sensed_feedback_us=g.sensed_feedback_us.median()))
    pd.DataFrame(rows).to_csv(dest/'summary.csv',index=False)
    make_figures(root,dest,m,e)
    # Preserve every recorded float64 value. Column-major storage compresses
    # repeated parameters without dropping samples or rounding positions.
    for regime,group in m.groupby('regime'):
        with ZipFile(dest/f'traces_{regime}.zip','w',compression=ZIP_DEFLATED,compresslevel=7) as archive:
            archive.writestr('columns.txt','\n'.join(COLUMNS))
            for row in group.itertuples():
                stem=f'{regime}__{row.case}__{row.method}'
                with np.load(root/'traces'/f'{stem}.npz') as data:
                    buffer=io.BytesIO()
                    np.save(buffer,np.asfortranarray(data['trajectory']))
                    archive.writestr(f'{row.case}__{row.method}.npy',buffer.getvalue())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DEFAULT_OUT)
    p.add_argument('--evidence',type=Path,default=EVIDENCE)
    args=p.parse_args()
    export(args.out,args.evidence)
