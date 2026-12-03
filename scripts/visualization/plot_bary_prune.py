"""Plot a synchronous optimum and its matched horizon expansion counts."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from scipy.spatial import ConvexHull
from formation.bary_prune.cases import random_case


def main():
    directory=Path('results/bary_prune')
    rows=[json.loads(line) for line in (directory/'runs.jsonl').read_text().splitlines()]
    rows=sorted((r for r in rows if (r['family'],r['n'],r['density'],r['epsilon'],r['seed'],r['mode'],r['repeat'])
                 ==('forest',5,5,.3,7,'incremental',0)),key=lambda r:r['enabled'])
    case=random_case(n=5,density=5,seed=7)
    ref=np.array([[case.points[i][v] for i,v in enumerate(state)] for state in rows[1]['path']])
    fig,(ax,bars)=plt.subplots(1,2,figsize=(10.4,4.5),gridspec_kw={'width_ratios':[1.5,1]},layout='constrained')
    for x,y,r in case.obstacles:
        ax.add_patch(Circle((x,y),r,facecolor='#41464d',zorder=4))
    for k in (0,len(ref)//2,len(ref)-1):
        p=ref[k]
        hull=p[ConvexHull(p).vertices]
        ax.plot(*np.vstack((hull,hull[:1])).T,color='#b3b5b4',lw=.75,ls='--')
    for i in range(case.n):
        color=plt.get_cmap('tab10')(i)
        ax.plot(*ref[:,i].T,color=color,lw=1.6,label=f'Robot {i+1}')
        ax.scatter(*ref[0,i],s=24,facecolor='white',edgecolor=color,zorder=5)
        ax.scatter(*ref[-1,i],s=27,marker='s',color=color,zorder=5)
    ax.set_aspect('equal')
    ax.set(xlabel='x (m)',ylabel='y (m)',title='Shortest synchronous route (10 steps)')
    ax.legend(ncol=3,fontsize=7,loc='lower center',bbox_to_anchor=(.5,-.36))
    for i,r in enumerate(rows):
        bars.bar([h['T']+(i-.5)*.34 for h in r['horizons']],
                 [h['expanded'] for h in r['horizons']],width=.34,
                 color=('#788390','#19866c')[i],label=('Off','On')[i])
    bars.set(xticks=[8,9,10],xlabel='Tested deadline (steps)',ylabel='Expanded joint states',
             title='Effect of pruning at each deadline')
    bars.legend()
    fig.savefig(directory/'forest_seed7_route.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    main()
