"""Eight-car time-window CBS route from the saved generator and audited solution."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from scripts.experiments.benchmark_affine_window import make_case


def main():
    folder = Path('results/affine_window_cbs/paired')
    rows = [json.loads(l) for l in (folder/'connected_forests.jsonl').read_text().splitlines()]
    r = next(row for row in rows if row['variant']=='window' and row['n']==8 and
             row['epsilon']==.30 and row['seed']==21 and row['status']=='success')
    c = make_case(r)
    pos = np.array([[p[v] for p,v in zip(c.points,state)] for state in r['path']])
    fig, axes = plt.subplots(1,3,figsize=(14,4.7),layout='constrained')
    for a,k in zip(axes, [2,5,r['T']]):
        for x,y,radius in c.obstacles:
            a.add_patch(Circle((x,y),radius,color='#495057',zorder=3))
        for i in range(c.n):
            color = plt.cm.tab10(i)
            a.plot(*pos[:k+1,i].T,color=color,lw=1.7)
            a.scatter(*pos[0,i],s=25,marker='o',facecolors='white',edgecolors=color,zorder=3)
            a.add_patch(Circle(pos[k,i],c.radius,color=color,zorder=4))
            if k==r['T']:
                a.annotate(str(i+1),pos[k,i],xytext=(4,4),textcoords='offset points',fontsize=8)
        a.set_aspect('equal')
        a.set_xlim(pos[:,:,0].min()-.4,pos[:,:,0].max()+.5)
        a.set_ylim(pos[:,:,1].min()-.4,pos[:,:,1].max()+.5)
        a.set_title(f'Step {k} of {r["T"]}')
        a.set_xlabel('x (m)')
    axes[0].set_ylabel('y (m)')
    fig.suptitle('Eight-car affine CBS route · 5 pillars · seed 21')
    fig.savefig(folder/'eight_car_route.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    main()
