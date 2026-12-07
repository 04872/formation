"""Plot audited end-to-end outcomes on the completed paired maps."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from matplotlib.patches import Circle, Rectangle
import numpy as np
from scipy.spatial import ConvexHull

from .report_formation_comparison import DEFAULT_ROOT, TOLERANCES


def plot_first_case(root):
    from formation.bary_prune.ack_model import build_ack_lattice
    from scripts.experiments.formation_cbs_cases import line_lattice

    case=json.loads((root/'cases.json').read_text())[0]
    template=np.asarray(case['template'])
    hull=ConvexHull(template).vertices
    hull=np.r_[hull,hull[0]]
    colors=('#0072b2','#dd6818','#009e73','#a95a99')
    plans=(('line','native20','CBS-M (2020)'),('line','swarm20','SWARM-MAPF'),
           ('line','full','Affine CBS'),('ack','scmp','SCMP'),('ack','full','Affine CBS'))
    lattices={'line':line_lattice(case),'ack':build_ack_lattice(case)}
    traces={}
    snapshots={}
    # Four noncollinear template points have one affine dependency. For this
    # example its normalized residual equals the Euclidean minimax fit error.
    _,_,vh=np.linalg.svd(np.column_stack((np.ones(len(template)),template)).T)
    weights=vh[-1]/np.abs(vh[-1]).sum()
    for space,method,_ in plans:
        tag='e010' if method=='full' else 'native'
        file=f"{case['id']}__{space}__{method}__{tag}.json"
        row=json.loads((root/'raw'/file).read_text())
        if row['status']!='success': continue
        paths=[]
        for i,route in enumerate(row['paths']):
            points=[case['starts'][i][:2]]
            for pid in route:
                move=lattices[space].primitives[pid]
                points.extend(move.pose(move.dt*f)[:2] for f in np.linspace(0,1,17)[1:])
            xy=np.asarray(points)
            paths.append(np.pad(xy,((0,16*row['T']+1-len(xy)),(0,0)),mode='edge'))
        traces[space,method]=paths
        if method in ('native20','scmp'):
            errors=np.linalg.norm(np.einsum('i,itj->tj',weights,paths),axis=1)
            snapshots[space]=int(np.flatnonzero(errors>=errors.max()-1e-10)[0])
    fig=plt.figure(figsize=(12,7.6))
    grid=fig.add_gridspec(2,6)
    xmin,xmax,ymin,ymax=case['bounds']
    for j,(space,method,label) in enumerate(plans):
        ax=fig.add_subplot(grid[0,2*j:2*j+2] if j<3 else grid[1,1+2*(j-3):3+2*(j-3)])
        for x,y,r in case['circles']:
            ax.add_patch(Circle((x,y),r,facecolor='.7',edgecolor='.45',lw=.6))
        for x0,x1,y0,y1 in case['boxes']:
            ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,facecolor='.7',edgecolor='.45',lw=.6))
        tag='e010' if method=='full' else 'native'
        file=f"{case['id']}__{space}__{method}__{tag}.json"
        row=json.loads((root/'raw'/file).read_text())
        ax.set_title(f'{"Grid" if space=="line" else "Ackermann"} · {label}',fontsize=11)
        if row['status']=='success':
            metrics=json.loads((root/'audit'/file).read_text())['metrics']
            middle=[]
            snapshot=snapshots[space]
            for i,xy in enumerate(traces[space,method]):
                c=colors[i%len(colors)]
                ax.plot(*xy.T,color=c,lw=1.4,alpha=.9)
                ax.scatter(*xy[0],marker='o',s=36,facecolors='white',edgecolors=c,zorder=4)
                ax.scatter(*xy[-1],marker='x',s=36,color=c,zorder=4)
                pos=min(snapshot,len(xy)-1)
                middle.append(xy[pos])
                ax.scatter(*xy[pos],s=20,color=c,zorder=5)
            ax.plot(*np.asarray(middle)[hull].T,color='.25',ls=':',lw=1)
            err=metrics['affine_max_upper']
            dt=lattices[space].primitives[0].dt
            detail=(f"T = {row['duration_s']:.1f} s     max affine error ≈ {err:.3f} m"
                    f"\nsnapshot at {snapshot*dt/16:.2f} s")
        else:
            detail=row['status']
        ax.set_xlabel(detail,fontsize=9)
        ax.set(xlim=(xmin,xmax),ylim=(ymin,ymax),aspect='equal',
               xticks=np.arange(xmin,xmax+1,3),yticks=np.arange(ymin,ymax+1,3))
        ax.tick_params(labelsize=8)
    fig.legend(handles=[Line2D([0],[0],ls='',marker='o',mfc='white',mec='.3',label='Start'),
                        Line2D([0],[0],ls='',marker='x',color='.3',label='Goal'),
                        Line2D([0],[0],ls=':',marker='o',color='.3',label='Formation at the common snapshot time')],
               loc='lower center',ncols=3,frameon=False)
    fig.tight_layout(rect=[0,.05,1,1],h_pad=1.6)
    fig.savefig(root/'comparison_first_case_paths.png',dpi=190)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    parser.add_argument('--example-only',action='store_true')
    args=parser.parse_args()
    root=args.root
    plot_first_case(root)
    if args.example_only:
        return
    with (root/'comparison_individual.csv').open() as f:
        rows={(r['space'],r['method'],float(r['epsilon']),int(r['n'])):r
              for r in csv.DictReader(f) if r['n']!='all' and r['density']=='all' and r['cutoff_s']=='90'}
    palettes={'native20':('#4c78a8','CBS-M (2020)'), 'swarm20':('#54a24b','SWARM-MAPF'),
              'scmp':('#b279a2','SCMP'), 'full':('#d25722','Affine CBS (full)')}
    fig,axs=plt.subplots(2,2,figsize=(9,6.8),sharex=True,sharey=True)
    for c,(space,methods) in enumerate((('line',('native20','swarm20','full')),('ack',('scmp','full')))):
        for i,eps in enumerate(TOLERANCES):
            ax=axs[i,c]
            unresolved=0
            for method in methods:
                vals=[rows[space,method,eps,n] for n in (4,6,8)]
                if any(r['pending']!='0' or r['audit_pending']!='0' for r in vals):
                    raise ValueError('Complete planning and audit every task before plotting success rates')
                unresolved+=sum(int(r['qualified_unknown']) for r in vals)
                color,label=palettes[method]
                ax.plot([4,6,8],[float(r['safe_arrival_rate']) for r in vals],ls='--',
                        marker='o',mfc='white',color=color,linewidth=1,alpha=.85)
                ax.plot([4,6,8],[float(r['qualified_all_rate']) for r in vals],ls='-',
                        marker='o',color=color,linewidth=1.7,label=label)
            if unresolved:
                ax.text(.03,.05,f'{unresolved} unresolved audits across methods',transform=ax.transAxes,fontsize=8)
            ax.set_title(f'{"Grid" if space=="line" else "Ackermann"}   |   ε = {eps:.2f} m')
            ax.set(ylim=(-.04,1.04),xticks=(4,6,8),yticks=(0,.25,.5,.75,1))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis='y',alpha=.2)
            if i==1: ax.set_xlabel('Robots')
            if c==0: ax.set_ylabel('Share of all tasks')
            if i==0: ax.legend(fontsize=8,loc='best')
    fig.legend(handles=[Line2D([0],[0],color='.2',ls='--',marker='o',mfc='white',label='Safe arrival'),
                        Line2D([0],[0],color='.2',ls='-',marker='o',label='Safe arrival within affine tolerance')],
               loc='lower center',ncols=2,frameon=False)
    fig.tight_layout(rect=[0,.065,1,1])
    fig.savefig(root/'comparison_success_by_size.png',dpi=195)
    plt.close(fig)


if __name__=='__main__':
    main()
