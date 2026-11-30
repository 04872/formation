#!/usr/bin/env python3
"""Compare completed U-scene executions; no planner or simulation replay."""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.diagnostics.report_ridge_closed_loop import load, decision_summary, METHOD_KEYS
from scripts.diagnostics.summarize_closed_loop_backup import summarize
from scripts.diagnostics.summarize_persistent_learning import timing
from scripts.paper_formation.audit_paper_formation import audit, audit_regions

ROOT = Path('results/three_routes')
OUT = ROOT/'local_residual_closed_loop_500s'
CASES = [('J+H', ROOT/'local_residual_raw_500s'), ('Recursive ridge', ROOT/'ridge_learning_closed_loop_500s'), ('Local residual', OUT)]
METHOD_KEYS = METHOD_KEYS | {'history_local_residual', 'history_local_residual_config', 'history_local_residual_learning'}

def scalar_stats(values):
    v=np.asarray([x for x in values if x is not None and np.isfinite(x)],dtype=float)
    if not len(v): return None
    return {'count':int(len(v)), 'negative':int((v < -1e-9).sum()), 'zero':int((abs(v)<=1e-9).sum()), 'positive':int((v>1e-9).sum()), 'min':float(v.min()), 'median':float(np.median(v)), 'max':float(v.max())}

def analyze_decisions(p, dt):
    result=decision_summary(p,dt)
    rows=[m.get('statistics',{}).get('history_decision',{}) for m in p['frontend_metadata']]
    candidates=[c for d in rows for c in d.get('candidates',[])]
    result['candidate_correction_distribution']=scalar_stats([c.get('correction') for c in candidates])
    result['root_target_distribution']=scalar_stats([d.get('root_target') for d in rows])
    result['bellman_residual_distribution']=scalar_stats([d.get('delta') for d in rows])
    result['written_coefficient_distribution']=scalar_stats([d.get('coefficient') for d in rows])
    result['root_correction_distribution']=scalar_stats([d.get('root_correction') for d in rows])
    result['rounds_with_nonzero_candidate_correction']=sum(any(abs(c.get('correction',0)) > 1e-9 for c in d.get('candidates',[])) for d in rows)
    result['coverage_definition']='nonzero recorded correction at evaluated candidate; kernel support with zero summed correction is not counted'
    result['candidate_correction_recorded']=sum(c.get('correction') is not None for c in candidates)
    result['candidate_field_names']=sorted({k for c in candidates for k in c})
    result['decision_field_names']=sorted({k for d in rows for k in d})
    return result

def build():
    data={}
    for seed in (0,1):
        for name,root in CASES:
            path=root/'rrt_affine'/f'seed_{seed}'
            missing=[f for f in ('trajectory.npz','planning.json','metrics.json','configuration.json','regions.npz') if not (path/f).exists()]
            if missing: raise FileNotFoundError(f'{path}: {missing}')
            data[seed,name]=(path,*load(path))
    fig,axes=plt.subplots(2,3,figsize=(17,6),sharex=True,sharey=True,constrained_layout=True)
    expected=np.array([[14,14,31,14.5],[14,25.5,31,26],[30.5,14,31,26]])
    report={'definitions':{'trajectory':'actual saved execution; 500 s unless goal reached earlier','goal':'every assigned member position error < 0.4 m and speed < 0.1 m/s','opening_exit':'individual center first inside cavity, then x < 14 with 14.5 < y < 25.5','wall_follow_through':'after individual opening exit, center x > 31 and y < 14 or y > 26; a point event, not whole-disk clearance','safety':'independent straight segments joining Euler execution states and SFC audit; not a continuous jerk trajectory','runtime':'synchronous offline wall time; computation does not advance simulation time'},'runs':{}}
    for seed in (0,1):
        ref=data[seed,'J+H']
        for col,(name,_) in enumerate(CASES):
            path,d,m,p,c=data[seed,name]
            for key in ('rectangles','reference','goal_center'):
                if not np.array_equal(d[key],ref[1][key]): raise ValueError(f'{path}: mismatched {key}')
            if not np.allclose(d['rectangles'],expected): raise ValueError('U geometry mismatch')
            s=summarize(d,m); pos=d['states'][:,:,:2]; center=pos.mean(axis=1); dt=float(d['dt']); times=np.arange(len(pos))*dt
            s['members_ever_entered']=sum(x['first_inside_s'] is not None for x in s['members'])
            s['members_ever_exited_opening']=sum(x['first_exit_through_opening_s'] is not None for x in s['members'])
            s['members_final_in_cavity']=int(((pos[-1,:,0]>=14)&(pos[-1,:,0]<30.5)&(pos[-1,:,1]>14.5)&(pos[-1,:,1]<25.5)).sum())
            wall=[]
            for i,member in enumerate(s['members']):
                t=member['first_exit_through_opening_s']
                mask=(times>t)&(pos[:,i,0]>31)&((pos[:,i,1]<14)|(pos[:,i,1]>26)) if t is not None else np.zeros(len(pos),bool)
                hits=np.flatnonzero(mask); wall.append(float(hits[0]*dt) if len(hits) else None)
            s['member_first_beyond_wall_after_opening_exit_s']=wall
            s['members_ever_beyond_wall_after_opening_exit']=sum(t is not None for t in wall)
            start=max(0,len(pos)-1-round(100/dt))
            s['last_100s_center_net_m']=float(np.linalg.norm(center[-1]-center[start]))
            s['last_100s_center_path_m']=float(np.linalg.norm(np.diff(center[start:],axis=0),axis=1).sum())
            s['last_100s_member_net_m']=np.linalg.norm(pos[-1]-pos[start],axis=1).tolist()
            s['last_100s_member_path_m']=np.linalg.norm(np.diff(pos[start:],axis=0),axis=2).sum(axis=0).tolist()
            s['wall_s']=m.get('simulation_wall_seconds'); s['frontend_seconds']=timing([x.get('frontend') for x in m.get('planning_stage_seconds',[])])
            s['decision']=analyze_decisions(p,dt)
            diff={k:[ref[4].get(k),c.get(k)] for k in sorted(ref[4].keys()|c.keys()) if ref[4].get(k)!=c.get(k)}
            s['configuration']=c; s['config_differences_from_jh']=diff
            s['config_nonmethod_differences_from_jh']={k:v for k,v in diff.items() if k not in METHOD_KEYS}
            s['source']=str(path)
            saved=path/'audit.json'
            print('Auditing or loading',path,flush=True)
            if saved.exists(): s['independent_safety']=json.loads(saved.read_text())[0]
            else:
                s['independent_safety']=audit(path/'trajectory.npz')
                s['independent_safety']['regions']=audit_regions(path/'trajectory.npz')
                saved.write_text(json.dumps([s['independent_safety']],indent=2,allow_nan=False)+'\n')
            report['runs'][f'{name} seed {seed}']=s
            ax=axes[seed,col]
            for x0,y0,x1,y1 in d['rectangles']: ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,color='#343a45'))
            for i in range(pos.shape[1]): ax.plot(pos[:,i,0],pos[:,i,1],lw=.8,alpha=.72,color=plt.cm.tab10(i),label=f'{i+1}')
            ax.plot(center[:,0],center[:,1],color='black',lw=1.4,label='center')
            ax.scatter(*center[0],color='green',s=28,label='start'); ax.scatter(*center[-1],marker='x',color='red',s=45,label='end'); ax.scatter(*d['goal_center'],marker='*',color='purple',s=65,label='goal')
            ax.plot([14,14],[14.5,25.5],':',color='#d68b00')
            for t in np.arange(0,len(center)*dt,100):
                q=center[min(round(t/dt),len(center)-1)]; ax.annotate(f'{t:.0f}',q,fontsize=6)
            ax.set(title=f'{name} · seed {seed}',xlabel='x (m)',ylabel='y (m)',aspect='equal'); ax.grid(alpha=.2)
            print(name,seed,'duration',s['duration_s'],'exit',s['members_ever_exited_opening'],'inside',s['members_final_in_cavity'],'goal',s['actual_goal_first_s'],'wall',s['wall_s'],'safety',s['independent_safety']['continuous_safety_certified_by_audit'],flush=True)
    axes[0,0].legend(fontsize=6,ncol=2,loc='upper left')
    fig.savefig(OUT/'local_residual_comparison.png',dpi=180); plt.close(fig)
    (OUT/'local_residual_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
if __name__=='__main__': build()
