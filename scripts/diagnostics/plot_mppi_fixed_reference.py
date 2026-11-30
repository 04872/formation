#!/usr/bin/env python3
"""Plot member paths for the fixed-reference MPPI fork experiment."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

p=Path('results/three_routes/mppi_tracking_u/fixed_reference')
fig,axes=plt.subplots(2,2,figsize=(13,10),constrained_layout=True)
for ax,t in zip(axes.flat,(20,240,300,400)):
    a=np.load(p/f'window_{t}_fixed.npz')
    b=np.load(p/f'window_{t}_recorded.npz')
    for i in range(a['actual'].shape[1]):
        color=plt.cm.tab10(i)
        x=a['actual'][:,i]; y=b['actual'][:,i]; r=a['fixed_reference'][:,i]
        ax.plot(x[:,0],x[:,1],color=color,lw=1.5)
        ax.plot(y[:,0],y[:,1],color=color,lw=1,ls='--')
        ax.plot(r[:,0],r[:,1],color=color,lw=1,ls=':')
        ax.scatter(x[0,0],x[0,1],color=color,s=10)
    for x0,y0,x1,y1 in ((14,14,31,14.5),(14,25.5,31,26),(30.5,14,31,26)):
        ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,color='grey',alpha=.4))
    ax.set_title(f'{t} s'); ax.set_aspect('equal',adjustable='datalim');ax.grid(alpha=.2)
    ax.set_xlabel('x (m)');ax.set_ylabel('y (m)')
fig.suptitle('solid: fixed reference; dashed: recorded plans; dotted: fixed target')
fig.savefig(p/'comparison.png',dpi=150)
