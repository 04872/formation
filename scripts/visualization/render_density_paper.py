#!/usr/bin/env python3
"""Matched density trajectories and two-method videos on a shared simulation clock."""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'diagnostics'))
from scripts.diagnostics.paper_metrics import formation_error
from scripts.diagnostics.report_paper_density import case_common

ROOT = Path('results/three_routes/paper_density_rerun_20261201')
FFMPEG = '/home/eai/projects/env-rebuilt/bin/ffmpeg'
FFPROBE = '/home/eai/projects/env-rebuilt/bin/ffprobe'
ROUTES = [('paper_affine', 'Affine + MPPI'), ('rrt_affine', 'RRT-affine + MPPI')]
DENSITIES = [('sparse', 'Sparse'), ('medium', 'Middle'), ('dense', 'Dense')]
COLORS = ['#dc3545','#0077b6','#28a161','#af40bc','#df8c14','#00a5a5']
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
BOLD = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'


def read_case(root, density, map_seed, route, seed):
    p=root/f'{density}_map{map_seed}'/route/f'seed_{seed}'
    needed=['configuration.json','trajectory.npz','metrics.json','audit.json']
    if not all((p/x).is_file() for x in needed):
        return None
    with np.load(p/'trajectory.npz',allow_pickle=False) as z:
        names=['states','dt','robot_radius','resolution','origin','rectangles','centered_reference','assignment_history','start_center','goal_center','occupancy']
        a={name:z[name] for name in names}
    metrics=json.loads((p/'metrics.json').read_text())
    audit=json.loads((p/'audit.json').read_text())[0]
    common, detail = case_common(p, route, seed)
    a.update(path=str(p), metrics=metrics, audit=audit, common=common, detail=detail)
    return a


def edges(reference):
    dist=np.linalg.norm(reference[:,None]-reference[None,:],axis=2)
    nearest=dist[np.triu_indices(len(reference),1)].min()
    return [(i,j) for i in range(len(reference)) for j in range(i+1,len(reference)) if np.isclose(dist[i,j],nearest,rtol=1e-6,atol=1e-9)]


def edge_members(case,tick):
    inv=np.argsort(case['assignment_history'][tick])
    return [(inv[i],inv[j]) for i,j in edges(case['centered_reference'])]


def status(case):
    if case['common']['success_with_safety_and_dynamics']:
        return 'SUCCESS'
    detail=case['detail']; failures=[]
    if not detail['common_goal_met_at_end'] or case['metrics']['termination'] != 'goal_reached':
        failures.append(str(case['metrics']['termination']).upper())
    if not detail['continuous_safety_passed']: failures.append('SAFETY')
    if not detail['dynamic_limits_passed']: failures.append('DYNAMICS')
    if not detail['sfc_audit_passed']: failures.append('SFC')
    return 'FAILED: ' + '/'.join(failures)


def formation(ax,case,tick,alpha=.45,color='#d33',lw=.9):
    pts=case['states'][tick,:,:2]
    for i,j in edge_members(case,tick):
        ax.plot(pts[[i,j],0],pts[[i,j],1],color=color,alpha=alpha,lw=lw,zorder=4)
    ax.scatter(pts[:,0],pts[:,1],s=3,c=color,alpha=alpha,zorder=5)


def pair(root,density,map_seed,seed):
    cases=[read_case(root,density,map_seed,route,seed) for route,_ in ROUTES]
    if any(c is None for c in cases):return None
    if not np.array_equal(cases[0]['rectangles'],cases[1]['rectangles']):
        raise ValueError(f'paired obstacle maps differ: {density} map {map_seed} seed {seed}')
    return cases


def plot_combination(root,out,map_seed,seed):
    groups=[pair(root,d,map_seed,seed) for d,_ in DENSITIES]
    if any(g is None for g in groups):return False
    fig,axes=plt.subplots(2,3,figsize=(18,10),layout='constrained')
    for col,((_,title),cases) in enumerate(zip(DENSITIES,groups)):
      for row,(case,(_,name)) in enumerate(zip(cases,ROUTES)):
        ax=axes[row,col];states=case['states'][:,:,:2];n=len(states);ref=case['centered_reference'];assignment=case['assignment_history']
        extent=(float(case['origin'][0]),float(case['origin'][0])+case['occupancy'].shape[0]*float(case['resolution']),float(case['origin'][1]),float(case['origin'][1])+case['occupancy'].shape[1]*float(case['resolution']))
        for x0,y0,x1,y1 in case['rectangles']:
            ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,facecolor='#444',edgecolor='none',alpha=.85,zorder=1))
        for i,c in enumerate(COLORS[:states.shape[1]]):
            ax.plot(states[::max(1,round(.1/float(case['dt']))),i,0],states[::max(1,round(.1/float(case['dt']))),i,1],color=c,lw=.8,alpha=.8,zorder=2)
        formation(ax,case,0,alpha=.38);ax.text(*states[0].mean(axis=0),'A',fontsize=8,weight='bold')
        center=states.mean(axis=1); start=case['start_center']; goal=case['goal_center']
        for label,fraction in zip('BCD',(.25,.5,.75)):
            threshold=start[0]+fraction*(goal[0]-start[0]);indices=np.flatnonzero(center[:,0]>=threshold)
            if len(indices):
                idx=int(indices[0]);formation(ax,case,idx);ax.text(*center[idx],label,fontsize=8,weight='bold')
        formation(ax,case,n-1,alpha=.9,lw=1.2);ax.text(*center[-1],'E',fontsize=8,weight='bold')
        error=formation_error(states,ref,assignment); worst=int(np.argmax(error));pos=center[worst]
        ax.plot(*pos,marker='x',color='black',ms=5,zorder=6)
        # Match paper: inset is an enlarged actual formation at the sampled max error.
        inset=ax.inset_axes([.015,.59,.205,.39]);formation(inset,case,worst,alpha=1,lw=1.1)
        pts=states[worst];span=max(float(np.ptp(pts,axis=0).max()),.5);mid=pts.mean(axis=0)
        inset.set_xlim(mid[0]-.72*span,mid[0]+.72*span);inset.set_ylim(mid[1]-.72*span,mid[1]+.72*span);inset.set_aspect('equal');inset.set_xticks([]);inset.set_yticks([])
        inset.set_title(f'F  $e_f^{{max}}$={error[worst]:.4f}',fontsize=7,pad=1)
        ax.annotate('',xy=pos,xycoords='data',xytext=(.22,.65),textcoords='axes fraction',arrowprops={'arrowstyle':'->','lw':.8,'color':'black'})
        st=status(case);ax.text(.985,.025,st,ha='right',va='bottom',transform=ax.transAxes,fontsize=8,weight='bold',color='#14733d' if st=='SUCCESS' else '#ba2525',bbox={'facecolor':'white','alpha':.8,'edgecolor':'none'})
        ax.set_xlim(extent[:2]);ax.set_ylim(extent[2:]);ax.set_aspect('equal');ax.grid(alpha=.12,lw=.3)
        ax.set_title(f'{name}  ·  {title}',fontsize=10);ax.set_xlabel('x (m)');ax.set_ylabel('y (m)')
    fig.suptitle(f'Observed six-member trajectories  ·  map seed {map_seed}, planner seed {seed}\nA start · B/C/D first crossing of 25/50/75% start–goal x · E last state · F maximum sampled formation error',fontsize=12)
    p=out/f'figure9_map{map_seed}_seed{seed}.png';fig.savefig(p,dpi=160);plt.close(fig);print('FIGURE',p,flush=True);return True


def video(root,out,density,map_seed,seed,fps,speed):
    cases=pair(root,density,map_seed,seed)
    if cases is None:return False
    width,height=1200,560; font=ImageFont.truetype(FONT,16);bold=ImageFont.truetype(BOLD,18);small=ImageFont.truetype(FONT,13)
    backgrounds=[];box=(12,70,576,460)
    for case in cases:
        im=Image.new('RGB',(600,height),'white');draw=ImageDraw.Draw(im);res=float(case['resolution']);size=case['occupancy'].shape
        ext=(float(case['origin'][0]),float(case['origin'][0])+size[0]*res,float(case['origin'][1]),float(case['origin'][1])+size[1]*res)
        scale=min(box[2]/(ext[1]-ext[0]),box[3]/(ext[3]-ext[2]));ox=box[0]+(box[2]-scale*(ext[1]-ext[0]))/2;oy=box[1]+(box[3]-scale*(ext[3]-ext[2]))/2
        def xy(p):return (ox+(p[0]-ext[0])*scale,oy+(ext[3]-p[1])*scale)
        draw.rectangle((ox,oy,ox+(ext[1]-ext[0])*scale,oy+(ext[3]-ext[2])*scale),fill='#f8f9fa',outline='#9ba1a9')
        for x0,y0,x1,y1 in case['rectangles']:
            p0,p1=xy((x0,y1)),xy((x1,y0));draw.rectangle((*p0,*p1),fill='#515963')
        backgrounds.append((im,ext,scale,ox,oy))
    durations=[(len(c['states'])-1)*float(c['dt']) for c in cases];maximum=max(durations)
    frames=math.ceil(maximum*fps/speed)+1+fps
    output=out/f'video_{density}_map{map_seed}_seed{seed}.mp4'
    cmd=[FFMPEG,'-hide_banner','-loglevel','error','-y','-threads','1','-filter_threads','1','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}','-r',str(fps),'-i','-','-an','-c:v','libx264','-threads','1','-preset','veryfast','-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
      for frame in range(frames):
        clock=min(frame*speed/fps,maximum);image=Image.new('RGB',(width,height),'white')
        for col,(case,(_,name)) in enumerate(zip(cases,ROUTES)):
            im,ext,scale,ox,oy=backgrounds[col];panel=im.copy();draw=ImageDraw.Draw(panel)
            def xy(p):return (ox+(p[0]-ext[0])*scale,oy+(ext[3]-p[1])*scale)
            states=case['states'];dt=float(case['dt']);tick=min(int(np.floor(clock/dt+1e-9)),len(states)-1);p=states[tick,:,:2]
            st=status(case) if clock>=durations[col]-1e-10 else 'RUNNING'
            draw.text((12,7),name,font=bold,fill='#202a35');draw.text((12,32),f'{st}  |  observed {min(clock,durations[col]):.1f} s / {durations[col]:.1f} s',font=small,fill='#9b2626' if st.startswith('FAILED') else '#334155')
            stride=max(1,round(.2/dt))
            for i,c in enumerate(COLORS[:len(p)]):
                trail=[xy(v) for v in states[:tick+1:stride,i,:2]]
                if len(trail)>1:draw.line(trail,fill=c,width=2)
            for i,j in edge_members(case,tick):draw.line((xy(p[i]),xy(p[j])),fill='#d03434',width=2)
            for i,c in enumerate(COLORS[:len(p)]):
                x,y=xy(p[i]);draw.ellipse((x-3,y-3,x+3,y+3),fill=c)
            image.paste(panel,(col*600,0))
        draw=ImageDraw.Draw(image);draw.text((14,540),f'Simulation t = {clock:.1f} s  |  {speed:g}x playback  |  completed/failed runs hold final recorded state',font=font,fill='#263447')
        proc.stdin.write(image.tobytes())
    finally:
        proc.stdin.close()
    if proc.wait()!=0:raise RuntimeError(f'ffmpeg failed: {output}')
    probe=json.loads(subprocess.check_output([FFPROBE,'-v','error','-show_entries','format=duration:stream=width,height,r_frame_rate,nb_frames','-of','json',str(output)]))
    info={'density':density,'map_seed':map_seed,'planning_seed':seed,'duration_sim_s':durations,'speed':speed,'fps':fps,'frames':frames,'ffprobe':probe,'file':str(output)}
    (out/f'video_{density}_map{map_seed}_seed{seed}.json').write_text(json.dumps(info,indent=2)+'\n')
    print('VIDEO',output,'duration',probe['format']['duration'],flush=True);return True


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--output',type=Path);p.add_argument('--fps',type=int,default=12);p.add_argument('--speed',type=float,default=8.);p.add_argument('--watch',action='store_true');args=p.parse_args()
    out=args.output or args.root/'visualizations';out.mkdir(parents=True,exist_ok=True)
    videos={(d,m,s) for d,_ in DENSITIES for m in (1,2) for s in (0,1)};figures={(m,s) for m in (1,2) for s in (0,1)}
    while videos or figures:
        progressed=False
        for d,m,s in sorted(videos):
            if video(args.root,out,d,m,s,args.fps,args.speed):videos.remove((d,m,s));progressed=True
        for m,s in sorted(figures):
            if plot_combination(args.root,out,m,s):figures.remove((m,s));progressed=True
        if not args.watch:break
        if not progressed:time.sleep(15)
    print('remaining videos',sorted(videos),'figures',sorted(figures),flush=True)

if __name__=='__main__':main()
