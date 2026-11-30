"""Measure one frozen Bellman batch on recorded four-car branches, without replanning."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from formation.local_affine.geometry import robot_positions
from formation.local_affine.history_local_residual import HistoryMultiUnionDecision

RESULTS = ROOT / 'results/three_routes'
ABLATION = RESULTS / 'compact_car_mlp_critic_ablation'
OUTPUT = ABLATION / 'update_probe'
BINS = np.array([0., .2, .4, .8, 1.6, np.inf])
TAPES = {
    'original': RESULTS / 'compact_car_mlp_refit',
    'rms': ABLATION / 'rms',
    'both': ABLATION / 'both',
    'reg': ABLATION / 'reg',
    'kernel': RESULTS / 'compact_car_kernel_refit',
}


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def quantiles(x):
    return dict(zip(('p10','median','p90'), map(float,np.quantile(x,[.1,.5,.9]))))


def features_and_jacobian(model, q, goal):
    x = model._features(q,goal)
    h = np.tanh(x @ model.w1 + model.b1)
    dh = (1-h*h) * model.w2
    jac = np.column_stack(((x[:,:,None]*dh[:,None,:]).reshape(len(x),-1),dh,h,np.ones(len(x))))
    return x,h,jac


def distances(a,b,ref):
    return np.linalg.norm(a[:,None]-b[None,:],axis=(2,3))/np.sqrt(len(ref))


def kernel_weights(end, src, dist, regions):
    def membership(x):
        return np.stack([np.all(x @ h.T <= b+1e-9,axis=-1) for h,b in regions],axis=-1)
    common = (membership(end)[:,None] & membership(src)[None,:]).any(axis=-1).all(axis=-1)
    return np.maximum(1.-dist/.4,0.)**2 * common


def compare_gaps(step):
    avg=step.mean()
    norm=rms(step)
    return dict(change_mean=float(avg),change_rms=norm,step_range=float(np.ptp(step)),
                centered_rms=float(step.std()),centered_fraction=float(step.std()/norm) if norm else 0.)


def record_bins(store, quantity, d, values):
    for i, (lo,hi) in enumerate(zip(BINS,BINS[1:])):
        mask=(d>=lo)&(d<hi)
        if np.any(mask):
            store[quantity,i].append(values[mask])


class InputGainProbe(HistoryMultiUnionDecision):
    """Diagnostic-only global length unit; preserves the physical RMS metric ratios."""
    def __init__(self,ref,length_unit):
        super().__init__(ref,approximator='mlp',member_rms=True)
        self.length_unit=length_unit

    def _features(self,qs,goal):
        return super()._features(qs,goal)/self.length_unit


def run_tape(tape, path):
    path = path / 'rrt_affine/seed_0'
    with np.load(path/'trajectory.npz') as tr:
        ref = tr['centered_reference']
        goal=np.r_[tr['goal_center'],np.eye(2).ravel()]
        dt=float(tr['dt'])
    with np.load(path/'regions.npz') as region_file:
        coeff, offsets=region_file['coefficients'],region_file['offsets']
        per=int(region_file['regions_per_plan'])
    log=json.loads((path/'planning.json').read_bytes())
    # Cross-scale models see the same residual tape from their identical initialization.
    # For regularized tapes also reconstruct the network that produced the log.
    methods=['original','rms','kernel'] if tape in ('original','kernel') else [tape]
    models={k:HistoryMultiUnionDecision(ref,approximator='mlp',member_rms=k in ('rms','both'),
                                        function_reg=k in ('reg','both')) for k in methods if k!='kernel'}
    if tape=='original':
        for unit in (2,4,8):
            name=f'rms_unit_{unit}m'
            methods.append(name)
            models[name]=InputGainProbe(ref,unit)
    rows=[]
    binned=defaultdict(lambda:defaultdict(list))
    max_replay_error=0.
    # Store native parameter states to attribute the cumulative gap on one fixed pair.
    native_history=[]
    probe=None
    def remember():
        if tape in models:
            net=models[tape]
            native_history.append((net.w1.copy(),net.b1.copy(),net.w2.copy(),net.b2))
    remember()
    for t,(tick,meta) in enumerate(zip(log['ticks'],log['frontend_metadata'])):
        d=meta.get('statistics',{}).get('history_decision',{})
        sources=[s for s in d.get('sources',[]) if s['skip'] is None]
        if not sources:
            continue
        pending=[({},np.asarray(s['source_q']),s['union_delta']) for s in sources]
        src=np.asarray([p[1] for p in pending]);delta=np.asarray([p[2] for p in pending])
        cs=[c for c in d.get('candidates',[]) if not np.array_equal(meta['tree'][c['endpoint']]['q'],goal)]
        if tape in models:
            actual=models[tape]._predict(src,goal,[])
            max_replay_error=max(max_replay_error,float(np.max(np.abs(actual-[s['source_correction'] for s in sources]))))
        if len(cs)<2:
            for model in models.values():
                model._train_mlp(pending,goal)
            remember()
            continue
        end=np.asarray([meta['tree'][c['endpoint']]['q'] for c in cs])
        src_xy,end_xy=robot_positions(src,ref),robot_positions(end,ref)
        dist=distances(end_xy,src_xy,ref)
        ii,jj=np.triu_indices(len(cs),1)
        d_pair=distances(end_xy,end_xy,ref)[ii,jj]
        regions=[]
        for k in range(t*per,(t+1)*per):
            mat=coeff[offsets[k]:offsets[k+1]]
            regions.append((mat[:,:2],mat[:,2]))
        for method in methods:
            bins=binned[method]
            row=dict(tape=tape,method=method,t=float(tick*dt),sources=len(src),candidates=len(end))
            if method=='kernel':
                transfer=kernel_weights(end_xy,src_xy,dist,regions)
                step=.5*(transfer@delta)
                if method==tape:
                    self_dist=distances(src_xy,src_xy,ref)
                    src_change=.5*(kernel_weights(src_xy,src_xy,self_dist,regions)@delta)
                    observed=np.asarray([s['source_correction_after']-s['source_correction'] for s in sources])
                    max_replay_error=max(max_replay_error,float(np.max(np.abs(src_change-observed))))
            else:
                model=models[method]
                xs,hs,gs=features_and_jacobian(model,src,goal)
                x,h,g=features_and_jacobian(model,end,goal)
                gram=g@gs.T
                transfer=gram/np.sum(gs**2,axis=1)[None,:]
                cos=gram/(np.linalg.norm(g,axis=1)[:,None]*np.linalg.norm(gs,axis=1))
                jacnorm=np.linalg.norm(g,axis=1)
                pair_cos=np.sum(g[ii]*g[jj],axis=1)/(jacnorm[ii]*jacnorm[jj])
                no_bias=g[:,:-1]
                nb_norm=np.linalg.norm(no_bias,axis=1)
                cos_nb=(no_bias[ii]*no_bias[jj]).sum(1)/np.maximum(nb_norm[ii]*nb_norm[jj],1e-30)
                row.update(saturated=float((np.abs(h)>.99).mean()),source_saturated=float((np.abs(hs)>.99).mean()),
                           jac_cos=float(np.median(pair_cos)),jac_cos_without_output_bias=float(np.median(cos_nb)),
                           source_candidate_cos=float(np.median(cos)))
                w1,b1,w2,b2=model.w1.copy(), model.b1.copy(), model.w2.copy(),model.b2
                before=h@w2+b2
                if tape==method:
                    max_replay_error=max(max_replay_error,float(np.max(np.abs(before-[c['correction'] for c in cs]))))
                model._train_mlp(pending,goal)
                hnew=np.tanh(x@model.w1+model.b1)
                after=hnew@model.w2+model.b2
                step=after-before
                bias=model.b2-b2
                readout=((h+hnew)/2)@(model.w2-w2)
                hidden=(hnew-h)@((model.w2+w2)/2)
                if not np.allclose(bias+readout+hidden,step,atol=1e-10,rtol=0.):
                    raise ValueError('Finite-step decomposition inconsistent')
                row.update(bias_value=float(model.b2),mean_after=float(after.mean()),
                           nonbias_mean_after=float(after.mean()-model.b2), after_range=float(np.ptp(after)),
                           bias_step=float(bias),readout_mean=float(readout.mean()),readout_range=float(np.ptp(readout)),
                           hidden_mean=float(hidden.mean()),hidden_range=float(np.ptp(hidden)))
                # Learning-rate sensitivity at the same pre-update parameters and frozen labels.
                if method in ('original','rms'):
                    for factor in (.5,2.):
                        hlo=np.tanh(x@(w1+factor*(model.w1-w1))+b1+factor*(model.b1-b1))
                        other=hlo@(w2+factor*(model.w2-w2))+b2+factor*bias-before
                        row[f'range_lr_{factor}']=float(np.ptp(other))
                        row[f'mean_lr_{factor}']=float(other.mean())
            row.update(compare_gaps(step))
            record_bins(bins,'relative_source_transfer',dist,transfer)
            record_bins(bins,'pair_gap_change',d_pair,np.abs(step[ii]-step[jj]))
            rows.append(row)
            if method==tape and method!='kernel':
                a,b=int(np.argmax(after)),int(np.argmin(after))
                probe=(x[[a,b]],len(native_history),row['t'],[cs[a]['endpoint'],cs[b]['endpoint']])
        remember()
    pair={}
    if probe is not None:
        inputs,stop,at,ids=probe
        via_readout,via_hidden=0.,0.
        net_states=native_history[:stop+1]
        for old,new in zip(net_states,net_states[1:]):
            h0=np.tanh(inputs@old[0]+old[1])
            h1=np.tanh(inputs@new[0]+new[1])
            readout=((h0+h1)/2)@(new[2]-old[2])
            hidden=(h1-h0)@((new[2]+old[2])/2)
            via_readout+=float(readout[0]-readout[1])
            via_hidden+=float(hidden[0]-hidden[1])
        pred=h1@new[2]+new[3]
        pair=dict(t=at,ids=ids,steps=stop,readout=via_readout,hidden=via_hidden,bias=0.,gap=float(pred[0]-pred[1]))
        if abs(via_readout+via_hidden-pair['gap'])>1e-8:
            raise ValueError('Cumulative gap attribution inconsistent')
    if max_replay_error>1e-8:
        raise ValueError(f'{tape} reconstruction error {max_replay_error}')
    bins_out=[]
    for method,bins in binned.items():
        for (which,i),parts in bins.items():
            values=np.concatenate(parts)
            bins_out.append(dict(tape=tape,method=method,measure=which,lo=BINS[i],hi=BINS[i+1],
                                 count=len(values),mean=float(values.mean()),**quantiles(values)))
    return rows,bins_out,max_replay_error,pair


def write_csv(path,rows):
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def plot_matched(rows,bins):
    from matplotlib import pyplot as plt
    labels=dict(original='原尺度 MLP',rms='成员 RMS 尺度 MLP',kernel='局部核')
    colors=dict(original='#a45222',rms='#3756a5',kernel='#16826e')
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False})
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for method,label in labels.items():
        part=[r for r in rows if r['tape']=='original' and r['method']==method]
        c=colors[method]
        for col,measure in enumerate(('relative_source_transfer','pair_gap_change')):
            data=sorted((r for r in bins if r['tape']=='original' and r['method']==method and r['measure']==measure),key=lambda r:r['lo'])
            axes[1,col].plot(range(len(data)),[r['median'] for r in data],'.-',color=c,label=label)
        if method!='kernel':
            # 20-round means preserve the order of appearance of the configurations.
            groups=[part[i:i+20] for i in range(0,len(part),20)]
            axes[0,0].plot([np.mean([r['t'] for r in g]) for g in groups],
                           [100*np.mean([r['saturated'] for r in g]) for g in groups],color=c,label=label)
        ax=axes[0,1]
        ix=list(labels).index(method)
        for j,key in enumerate(('change_rms','centered_rms')):
            vals=np.asarray([r[key] for r in part])
            ax.bar(ix+(j-.5)*.28,np.median(vals),width=.27,color=c,alpha=(.4 if j==0 else 1))
    axes[0,0].set(title='候选隐藏单元饱和比例',xlabel='记录时间（s）',ylabel='|tanh| > 0.99 的比例（%）')
    axes[0,0].legend(frameon=False,fontsize=9)
    axes[0,1].set(title='单步候选价值变化，500 轮中位数',yscale='log',ylabel='RMS（浅：总变化，深：扣除共同变化）')
    axes[0,1].set_xticks(range(3),['原尺度 MLP','RMS 尺度 MLP','局部核'])
    for ax,title,xlabel in zip(axes[1],['单个源点向候选传递的相对更新','同轮任意两个候选的单步分差变化'],
                              ['源点到候选的成员 RMS 距离（m）','两候选间的成员 RMS 距离（m）']):
        ax.set(title=title,xlabel=xlabel)
        ax.set_xticks(range(5),['[0, 0.2)','[0.2, 0.4)','[0.4, 0.8)','[0.8, 1.6)','≥1.6'])
    axes[1,0].set_ylabel('相对源点自身响应，中位数')
    axes[1,1].set_ylabel('绝对分差变化，中位数');axes[1,1].set_yscale('log')
    axes[1,0].legend(frameon=False,fontsize=9)
    for ax in axes.flat:
        ax.grid(axis='y',alpha=.18)
    fig.suptitle('同一批 Bellman 残差对四车候选配置的影响｜原 MLP 闭环记录，种子 0')
    fig.savefig(OUTPUT/'matched_updates.png',dpi=155)
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    rows=[];bins=[];report={}
    for tape,path in TAPES.items():
        subset,b,err,pair=run_tape(tape,path)
        rows.extend(subset);bins.extend(b)
        report[tape]={}
        for method in dict.fromkeys(r['method'] for r in subset):
            part=[r for r in subset if r['method']==method]
            summary={k:quantiles([r[k] for r in part]) for k in part[0] if k not in ('tape','method')}
            report[tape][method]=dict(rounds=len(part),summary=summary,last=part[-1])
            if tape==method:
                report[tape][method]['max_replay_error']=err
                report[tape][method]['fixed_pair']=pair
        print(tape,len(subset),err,flush=True)
    write_csv(OUTPUT/'rounds.csv',rows);write_csv(OUTPUT/'distance.csv',bins)
    (OUTPUT/'summary.json').write_text(json.dumps(report,indent=2))
    plot_matched(rows,bins)


if __name__=='__main__':
    main()
