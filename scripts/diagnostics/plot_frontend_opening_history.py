"""Plot every selected frontend polyline near the U opening, without execution data."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "results/three_routes/frontend_opening_u"
COLORS = ["#9d2427", "#ce640d", "#294fa3", "#167358", "#873e9d", "#007f97"]
TIME_COLORS = LinearSegmentedColormap.from_list("planning_time", ["#12518b","#197d91","#85579e","#bf4f28"])
WALLS = [(14,14,17,.5), (14,25.5,17,.5), (30.5,14,.5,12)]
plt.rcParams.update({"font.family":"Noto Sans CJK JP","axes.unicode_minus":False,
                     "pdf.fonttype":42,"font.size":10,"axes.titlelocation":"left"})


def backdrop(ax, limits):
    ax.set_xlim(limits[:2]); ax.set_ylim(limits[2:])
    ax.set_aspect("equal"); ax.set_axisbelow(True); ax.grid(color="#e6e9eb", linewidth=.55)
    for x,y,w,h in WALLS:
        ax.add_patch(Rectangle((x,y),w,h,facecolor="#555b60",edgecolor="none",zorder=2))
    ax.plot([14,14],[14.5,25.5],color="#393b40",ls=(0,(3,4)),lw=1.0,zorder=3)
    ax.tick_params(labelsize=8,length=2,color="#888")
    for spine in ax.spines.values(): spine.set_color("#c4c9cb")


def polylines(ax, paths, colors):
    ax.add_collection(LineCollection(paths, colors=colors, linewidths=1.15,alpha=.72,zorder=4))
    # Each arrowhead belongs to the final edge of one plan. Never join successive roots.
    ends=np.array([p[-1] for p in paths]); v=np.array([p[-1]-p[-2] for p in paths])
    n=np.linalg.norm(v,axis=1); ok=n>1e-7
    if np.any(ok):
        u=v[ok]/n[ok,None]; length=np.minimum(.115,.4*n[ok]); ortho=np.c_[-u[:,1],u[:,0]]
        tip=ends[ok]; base=tip-u*length[:,None]; offsets=ortho*(.45*length[:,None])
        heads=np.stack((base+offsets,tip,base-offsets),axis=1)
        ax.add_collection(LineCollection(heads,colors=np.asarray(colors)[ok],linewidths=.9,alpha=.93,zorder=5))
    if np.any(~ok):ax.scatter(*ends[~ok].T,s=3,c=np.asarray(colors)[~ok],zorder=5)


def top(fig, title, subtitle):
    fig.suptitle(title,x=.08,y=.989,ha="left",fontsize=18,weight="bold")
    fig.text(.08,.946,subtitle,fontsize=10,color="#38414a")


def render(name, run, slug, pdf):
    rows=run["near"]; ts=np.array([int(r["t"]) for r in rows]); xy=[np.array(r["xy"]) for r in rows]
    pts=np.concatenate(xy).reshape(-1,2);lo=pts.min(axis=0);hi=pts.max(axis=0)
    limits=(min(13.,np.floor(lo[0]-.4)),np.ceil(hi[0]+.4),min(13.,np.floor(lo[1]-.4)),max(27.,np.ceil(hi[1]+.4)))
    fig,axs=plt.subplots(2,3,figsize=(12.2,11.6),sharex=True,sharey=True)
    fig.subplots_adjust(left=.08,right=.98,top=.90,bottom=.095,hspace=.17,wspace=.15)
    top(fig,f"{name}｜开口附近全部 {len(rows)} 轮前端路径","按时间分成六格；每格叠画该时段内每一轮选中的完整折线。小箭头指向本轮终点，虚线为开口 x = 14 m。")
    for ax,ix in zip(axs.flat,np.array_split(np.arange(len(rows)),6)):
        backdrop(ax,limits)
        for m,color in enumerate(COLORS):
            paths=[xy[i][:,m,:] for i in ix]; polylines(ax,paths,[color]*len(ix))
        ax.set_title(f"{ts[ix[0]]}–{ts[ix[-1]]} s　·　{len(ix)} 轮",fontsize=12,weight="bold")
        ax.label_outer()
    fig.legend([Line2D([],[],color=c,lw=3) for c in COLORS],[f"{m} 号" for m in range(1,7)],
               ncol=6,loc="lower center",bbox_to_anchor=(.5,.018),frameon=False,columnspacing=2.2)
    fig.text(.077,.056,"横、纵轴分别为 x、y（m）。",fontsize=9,color="#51555a")
    fig.savefig(OUT/f"{slug}_windows.png",dpi=180); pdf.savefig(fig);plt.close(fig)

    fig=plt.figure(figsize=(12.2,13.5))
    grid=fig.add_gridspec(3,3,left=.08,right=.97,top=.896,bottom=.068,height_ratios=[1,1,.37],hspace=.25,wspace=.16)
    top(fig,f"{name}｜逐成员查看全部 {len(rows)} 轮","每格只画一名成员。所有格使用相同坐标与时间颜色；下方显示每轮 1 号成员的完整路径在 x 轴上的覆盖范围。")
    norm=Normalize(ts[0],ts[-1]); colors=TIME_COLORS(norm(ts))
    for m in range(6):
        ax=fig.add_subplot(grid[m//3,m%3]);backdrop(ax,limits)
        polylines(ax,[p[:,m,:] for p in xy],colors)
        ax.set_title(f"{m+1} 号成员",fontsize=12,weight="bold")
    bar=fig.add_axes([.63,.92,.30,.008]);cb=fig.colorbar(plt.cm.ScalarMappable(norm,TIME_COLORS),cax=bar,orientation="horizontal")
    cb.set_ticks(np.linspace(ts[0],ts[-1],4).round());cb.ax.tick_params(labelsize=8,length=2)
    ax=fig.add_subplot(grid[2,:]);minx=np.array([p[:,0,0].min() for p in xy]);maxx=np.array([p[:,0,0].max() for p in xy])
    ax.vlines(ts,minx,maxx,color=colors,lw=1.25)
    ax.axhline(14,color="#333",ls="--",lw=1)
    ax.text(ts[-1],14,"开口 x = 14 m ",ha="right",va="top",fontsize=9)
    i=minx.argmin(); ax.scatter(ts[i],minx[i],color="#242424",s=15,zorder=4)
    ax.annotate(f"{ts[i]} s：{minx[i]:.2f} m",(ts[i],minx[i]),xytext=(7,11),textcoords="offset points",fontsize=9)
    ax.set_xlim(ts[0]-2,ts[-1]+2);ax.set_ylim(min(13.4,minx.min()-.4),maxx.max()+.6);ax.grid(axis="y",alpha=.2)
    ax.set_xlabel("规划时刻（s）");ax.set_ylabel("1 号的 x（m）")
    ax.set_title("每条竖线表示一次规划从起点到终点覆盖的 x 范围",fontsize=10)
    fig.savefig(OUT/f"{slug}_members.png",dpi=180);pdf.savefig(fig);plt.close(fig)


def main():
    runs=json.loads((OUT/"selected_paths.json").read_text())
    with PdfPages(OUT/"all_frontend_rounds.pdf") as pdf:
        for name,run in runs.items():
            method,seed=name.split(" · 种子 ")
            slug={"局部核":"kernel","J+H":"jh","MLP":"mlp"}[method]+"_seed"+seed
            render(name,run,slug,pdf)


if __name__=="__main__":
    main()
