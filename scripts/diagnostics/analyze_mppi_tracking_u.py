"""Compare issued MPPI member references and actual motion in saved U-scene runs."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2] / "results/three_routes"
OUT = ROOT / "mppi_tracking_u"
RUNS = {"J+H": ROOT/"multi_successor_u_500s/raw",
        "kernel": ROOT/"mlp_critic_u_500s/kernel", "MLP": ROOT/"mlp_critic_u_500s/mlp"}


def member_positions(q, reference):
    return q[..., None, :2] + reference @ q[..., 2:].reshape(q.shape[:-1]+(2, 2)).swapaxes(-2,-1)


def rms(x):
    return float(np.sqrt(np.mean(np.sum(x*x,axis=-1))))


def summarize(rows):
    rows = list(rows)
    if not rows:
        return None
    fields = ("join_rms", "join_max", "end_rms", "end_max", "center_error", "relative_shape_error",
              "nonaffine_error", "requested", "actual", "switch_jump", "next_root_jump",
              "max_unreachable_at_200ms", "max_unreachable_at_1s", "original_plan_duration")
    result = {f:np.quantile([r[f] for r in rows if r[f] is not None],[.5,.9]).tolist()
              for f in fields if any(r[f] is not None for r in rows)}
    result["member_end_error_median"] = np.median([r["end_errors"] for r in rows],axis=0).tolist()
    result["n"]=len(rows)
    for excluded, sub in [("all",rows), ("steady",[r for r in rows if r["guidance_cos_prev"] is not None and r["guidance_cos_prev"]>.5]),
                          ("turn",[r for r in rows if r["guidance_cos_prev"] is not None and r["guidance_cos_prev"]<0])]:
        active=[r for r in sub if r["requested"]>=.1]
        if active:
            result[excluded]=dict(n=len(active),projection_median=float(np.median([r["projection"] for r in active])),
                                  opposite=sum(r["projection"]<0 for r in active),
                                  end_rms_median=float(np.median([r["end_rms"] for r in active])))
    previous=[r for r in rows if r["guidance_cos_prev"] is not None]
    result["plan_turned_over90"]=[sum(r["guidance_cos_prev"]<0 for r in previous), len(previous)]
    result["some_member_unreachable_200ms"]=sum(r["max_unreachable_at_200ms"]>1e-6 for r in rows)
    result["some_member_unreachable_1s"]=sum(r["max_unreachable_at_1s"]>1e-6 for r in rows)
    result["nonfitted"]=sum(not r["fitted_root"] for r in rows)
    for group in ("inner","outer"):
        ordered=[v for r in rows for v in r[group]]
        progress=[v for v in ordered if v[0]>=.1]
        back=[v for v in ordered if v[0]<=-.1]
        result[group]=dict(member_rounds=len(ordered), requested_progress=len(progress),requested_reverse=len(back),
                           achieved_progress=sum(v[1]>0 for v in progress),actual_reverse=sum(v[1]<0 for v in progress),
                           med_dx_actual_on_requested=float(np.median([v[1] for v in progress])) if progress else None)
    return result


def analyze(path):
    with np.load(path/"trajectory.npz") as d:
        states=d["uav_states"]; sampled=d["q_history"]; ref=d["reference"]; centered=d["centered_reference"]
        dt=float(d["dt"]); knot=float(d["prediction_dt"]); amax=float(d["a_max"]);h=round(knot/dt)
        cmd=d["uav_controls"]
    logs=json.loads((path/"planning.json").read_text())
    rows=[];old_path=old_motion=None; checks=dict(centered_member_error=0.,issued_reference_error=0.,route_vertex_error=0.)
    for i,(start,raw_path,order,meta) in enumerate(zip(logs["ticks"],logs["paths"],logs["assignments"],logs["frontend_metadata"])):
        if len(raw_path)==0:
            old_path=old_motion=None
            continue
        end=logs["ticks"][i+1] if i+1<len(logs["ticks"]) else len(states)-1
        order=np.asarray(order); q=np.asarray(raw_path); r=member_positions(q,ref[order]); n=(end-start)//h
        verts=np.asarray(meta["vertices_centered"]); vp=member_positions(verts,centered[order]); recon=[vp[0]]
        tree=meta["tree"]; route=meta["route"]
        if route:
            check=np.max(np.abs(verts[:len(route)]-np.array([tree[j]["q"] for j in route])))
            checks["route_vertex_error"]=max(checks["route_vertex_error"],float(check))
        for a,b in zip(vp,vp[1:]):
            nk=max(1,int(np.ceil(np.max(np.linalg.norm(b-a,axis=1))/(meta["reference_speed_m_s"]*knot))))
            recon.extend(a+(b-a)*(k/nk) for k in range(1,nk+1))
        checks["centered_member_error"]=max(checks["centered_member_error"],float(np.abs(np.asarray(recon)-r).max()))
        refs=r[np.minimum(np.arange(n),len(r)-1)]
        exported=member_positions(sampled[start+1:end+1],ref[order])
        checks["issued_reference_error"]=max(checks["issued_reference_error"],float(np.max(np.abs(exported-np.repeat(refs,h,axis=0)))))
        p=states[start,:,:2]; v=states[start,:,3:5]; actual=states[end,:,:2]-p
        requested=refs[-1]-p; follow=refs[-1]-refs[0]; err=p+actual-refs[-1]
        angle=None
        if old_motion is not None and rms(old_motion)>.05 and rms(follow)>.05:
            angle=float(np.sum(follow*old_motion)/(np.linalg.norm(follow)*np.linalg.norm(old_motion)))
        next_jump=rms(refs[0]-old_path) if old_path is not None else None
        # Kinematic necessary condition with the declared acceleration limit, even allowing any jerk.
        def missed(target,t):
            return float(np.maximum(np.linalg.norm(target-p-v*t,axis=-1)-.5*amax*t*t,0.).max())
        row=dict(time=start*dt,join_rms=rms(p-refs[0]),join_max=float(np.linalg.norm(p-refs[0],axis=1).max()),
                 end_rms=rms(err),end_max=float(np.linalg.norm(err,axis=1).max()),end_errors=np.linalg.norm(err,axis=1).tolist(),
                 end_position=(p+actual).tolist(),ref_end=refs[-1].tolist(),start_position=p.tolist(),ref_start=refs[0].tolist(),
                 center_error=float(np.linalg.norm(err.mean(axis=0))),relative_shape_error=rms(err-err.mean(axis=0)),
                 nonaffine_error=rms(err-np.c_[np.ones(len(ref)),ref[order]]@np.linalg.lstsq(np.c_[np.ones(len(ref)),ref[order]],err,rcond=None)[0]),
                 actual=rms(actual),requested=rms(requested),projection=float(np.sum(requested*actual)/max(np.sum(requested**2),1e-16)),
                 next_root_jump=next_jump,switch_jump=None,guidance_cos_prev=angle,fitted_root=meta["root_source"]=="fitted",
                 original_plan_duration=(len(r)-1)*knot,max_unreachable_at_200ms=missed(refs[0],knot),
                 max_unreachable_at_1s=missed(refs[-1],(end-start)*dt))
        if old_path is not None:rows[-1]["switch_jump"]=next_jump
        inside=(p[:,0]>=14)&(p[:,0]<30.5)&(p[:,1]>14.5)&(p[:,1]<25.5)
        outside=(p[:,0]>=14)&((p[:,1]<14)|(p[:,1]>26))
        row["inner"]=np.column_stack((-requested[inside,0],-actual[inside,0])).tolist()
        row["outer"]=np.column_stack((requested[outside,0],actual[outside,0])).tolist()
        rows.append(row)
        old_path=r[min(n,len(r)-1)];old_motion=follow
    # The plant integrates the sampled controls. Check the actual p,v,a at knot boundaries.
    t0=states[:-1:h]; t1=states[h::h]; u=cmd[::h,:,:3]; duration=h*dt
    p=t0[:,:,:3]+duration*t0[:,:,3:6]+(h*(h-1)/2)*dt**2*t0[:,:,6:9]+(h*(h-1)*(h-2)/6)*dt**3*u
    v=t0[:,:,3:6]+duration*t0[:,:,6:9]+(h*(h-1)/2)*dt**2*u
    a=t0[:,:,6:9]+duration*u
    checks["one_knot_pva_error"]=float(np.abs(np.concatenate([p,v,a],axis=-1)-t1[:,:,:9]).max())
    return rows,checks


def main():
    OUT.mkdir(parents=True,exist_ok=True); all_stats={}
    fig,ax=plt.subplots(2,3,figsize=(14,6.6),sharex=True,sharey=True,constrained_layout=True)
    for j,(name,root) in enumerate(RUNS.items()):
        for seed in range(2):
            rows,checks=analyze(root/"rrt_affine"/f"seed_{seed}")
            phases={k:summarize(r for r in rows if lo<=r["time"]<hi) for k,lo,hi in
                    [("approach",10,40),("late",300,500),("all",0,500)]}
            all_stats[f"{name} seed {seed}"]=dict(phases=phases,checks=checks)
            times=np.array([r["time"] for r in rows]); a=ax[seed,j]
            a.plot(times,[r["end_rms"] for r in rows],lw=.6,color="#225c9d",label="end of 1 s")
            a.plot(times,[r["join_rms"] for r in rows],lw=.55,color="#d26c2a",alpha=.75,label="start of 1 s")
            a.axvspan(300,500,color="grey",alpha=.08);a.set_title(f"{name} | seed {seed}");a.grid(alpha=.17)
            if j==0:a.set_ylabel("six-member RMS error (m)")
            if seed==1:a.set_xlabel("simulation time (s)")
            if seed==0 and j==0:a.legend()
            for r in rows: r.pop("inner");r.pop("outer")
            (OUT/f"tracking_{name.replace('+','')}_{seed}.json").write_text(json.dumps(rows,separators=(',',':'),allow_nan=False))
    fig.savefig(OUT/"rolling_tracking.png",dpi=155)
    (OUT/"rolling_summary.json").write_text(json.dumps(all_stats,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
