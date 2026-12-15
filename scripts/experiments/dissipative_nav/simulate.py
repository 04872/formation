"""Closed-loop integration with mandatory hybrid switches and held-input execution."""
from dataclasses import asdict
from math import hypot
from time import perf_counter_ns

import numpy as np
from scipy.integrate import Radau
from scipy.optimize import brentq, minimize_scalar

from .feedback import (OutsideDomain, energy, force, support, switch_margin,
                       velocities)

COLUMNS = ('time','x','y','vx','vy','lock','sigma','B','va','Uin','energy','nearest_d',
           'locked_d','nu','support','fx','fy','raw_accel','saturated','sensed','within_d0')
RESOLUTION = 1e-7


class Run:
    def __init__(self, case, cfg, method):
        self.case,self.cfg,self.method=case,cfg,method
        self.lock=None
        self.trace=[]
        self.events=[]
        self.status=None
        self.control_ns=self.cycle_ns=self.control_calls=0

    def scene(self,y):
        return [b.read(y[0],y[1],self.cfg.a,i) for i,b in enumerate(self.case.bodies)]

    def visible(self,rs):
        return [r for r in rs if r.d<=self.cfg.sensor]

    def feedback(self,y,rs):
        return force(y,self.visible(rs),self.lock,self.case.goal,self.cfg,self.method)

    def margin(self,y,rs):
        return switch_margin(y,self.visible(rs),self.lock,self.case.goal,self.cfg,self.method)

    def arrived(self,y):
        return min(self.cfg.pos_tol-hypot(y[0]-self.case.goal[0],y[1]-self.case.goal[1]),
                   self.cfg.vel_tol-hypot(*y[2:4]))

    def safety(self,rs):
        ds=min(r.d for r in rs)
        if self.lock and self.method!='no_outer':
            ds=min(ds,self.cfg.rho-rs[self.lock.index].d)
        return ds

    def command(self,y,rs,capped):
        f=self.feedback(y,rs)
        demand=hypot(*f)/self.cfg.mass
        if capped and demand>self.cfg.brake:
            f=tuple(x*self.cfg.brake/demand for x in f)
        return (*f,demand,int(capped and demand>self.cfg.brake))

    def record(self,t,y,rs,command):
        lock=self.lock
        r=rs[lock.index] if lock else None
        self.trace.append((t,*y,lock.index if lock else -1,lock.sigma if lock else 0,
                           lock.B if lock else np.nan,lock.va if lock else np.nan,
                           lock.Uin if lock else np.nan,energy(y,self.case.goal,self.cfg),
                           min(s.d for s in rs),r.d if r else np.nan,
                           lock.sigma*velocities(y,r)[1] if r else np.nan,
                           support(self.case.goal,r) if r else np.nan,*command,
                           sum(s.d<=self.cfg.sensor for s in rs),sum(s.d<self.cfg.d0 for s in rs)))

    def toggle(self,t,y,rs):
        margin,new=self.margin(y,rs)
        if self.lock:
            self.events[-1].update(exit_s=t,Vout=energy(y,self.case.goal,self.cfg),
                                   exit_support=support(self.case.goal,rs[self.lock.index]))
        else:
            self.events.append(dict(**asdict(new),enter_s=t,Vin=energy(y,self.case.goal,self.cfg),
                                    entry_speed=hypot(*y[2:4]),entry_d=rs[new.index].d,
                                    entry_support=support(self.case.goal,rs[new.index])))
        self.lock=new

    def ideal(self,max_step=.08,rtol=2e-7,capped=False):
        y=np.asarray(self.case.initial,float)
        t=0.
        solver=None
        rs=self.scene(y)
        if self.margin(y,rs)[0]>=0:
            self.toggle(t,y,rs)
        self.record(t,y,rs,self.command(y,rs,capped))
        def rhs(_,state):
            fx,fy,_,_=self.command(state,self.scene(state),capped)
            return (state[2],state[3],fx/self.cfg.mass,fy/self.cfg.mass)
        def jac(time,state):
            # Fixed local differences keep probes local even on a flat face
            # where a component of the exact derivative vanishes identically.
            base=np.asarray(rhs(time,state))
            matrix=np.empty((4,4))
            for i in range(4):
                h=1e-8*max(1.,abs(state[i]))
                shifted=state.copy()
                shifted[i]+=h
                try:
                    matrix[:,i]=(rhs(time,shifted)-base)/h
                except OutsideDomain:
                    shifted[i]=state[i]-h
                    matrix[:,i]=(base-rhs(time,shifted))/h
            return matrix
        while t<self.cfg.horizon:
            # Numerical stopping surface in the strictly feasible domain. Never
            # replace a small/negative distance by a floor in the controller.
            if solver is None:
                solver=Radau(rhs,t,y,self.cfg.horizon,rtol=rtol,atol=rtol*.01,jac=jac,
                             max_step=max_step,first_step=min(.001,max_step,self.cfg.horizon-t))
            try:
                solver.step()
            except OutsideDomain:
                # An implicit trial stage is not an accepted robot state.
                max_retry=min(solver.h_abs*.25,(self.cfg.horizon-t)*.25)
                if max_retry<1e-12:
                    self.status='integrator_unresolved'
                    break
                solver=Radau(rhs,t,y,self.cfg.horizon,rtol=rtol,atol=rtol*.01,jac=jac,
                             max_step=max_step,first_step=max_retry)
                continue
            if solver.status=='failed':
                self.status='integrator_unresolved'
                break
            dense=solver.dense_output()
            def guards(state):
                rr=self.scene(state)
                return (RESOLUTION-self.safety(rr),self.arrived(state),self.margin(state,rr)[0])
            left=t
            prev=guards(y)
            event=None
            # Bracket on both half-steps. Include the event state under each
            # adjacent mode, with identical p,v at the switch.
            for right in ((t+solver.t)*.5,solver.t):
                end=dense(right)
                last=guards(end)
                roots=[]
                for j,(u,v) in enumerate(zip(prev,last)):
                    if u<0<=v:
                        root=brentq(lambda s:guards(dense(s))[j],left,right,xtol=1e-12)
                        roots.append((root,j))
                if roots:
                    right,event=min(roots)
                    end=dense(right)
                rs=self.scene(end)
                self.record(right,end,rs,self.command(end,rs,capped))
                left,prev=right,last
                if event is not None:
                    break
            t,y=right,end
            if event==0:
                self.status='resolution_limit'
                break
            if event==1:
                self.status='arrived'
                break
            if event==2:
                self.toggle(t,y,rs)
                self.record(t,y,rs,self.command(y,rs,capped))
                # A mode-dependent arrival condition can become true at exit.
                if self.arrived(y)>=0:
                    self.status='arrived'
                    break
                solver=None
        self.status=self.status or 'timeout'

    def extra_hold_violation(self, held, dt, travel, start_readings, end_readings):
        """Optional interior check for a controller-specific moving boundary."""
        return None

    def sampled(self,dt):
        y=np.asarray(self.case.initial,float)
        rs=self.scene(y)
        for k in range(round(self.cfg.horizon/dt)):
            t=k*dt
            if self.arrived(y)>=0:
                self.record(t,y,rs,self.command(y,rs,True))
                self.status='arrived'
                return
            if self.margin(y,rs)[0]>=0:
                self.toggle(t,y,rs)
            cmd=self.command(y,rs,True)
            self.record(t,y,rs,cmd)
            ax,ay=cmd[0]/self.cfg.mass,cmd[1]/self.cfg.mass
            def held(h):
                return np.array((y[0]+h*(y[2]+.5*h*ax),y[1]+h*(y[3]+.5*h*ay),
                                 y[2]+h*ax,y[3]+h*ay))
            end=held(dt)
            rr=self.scene(end)
            # Distance is 1-Lipschitz; only a hold that could touch a boundary
            # needs an interior minimum check. Keep executing the already issued
            # hold to its end; after a violation the next feedback is undefined.
            travel=dt*(hypot(*y[2:4])+.5*dt*hypot(ax,ay))
            hit = self.extra_hold_violation(held, dt, travel, rs, rr)
            if hit is not None:
                at_hit = held(hit)
                self.record(t+hit,at_hit,self.scene(at_hit),cmd)
                self.record(t+dt,end,rr,cmd)
                self.status='moving_boundary_violation'
                return
            if min(self.safety(rs),self.safety(rr))<=travel:
                candidates=[(r.index,False) for r,s in zip(rs,rr) if min(r.d,s.d)<=travel]
                if self.lock and self.method!='no_outer':
                    i=self.lock.index
                    if self.cfg.rho-max(rs[i].d,rr[i].d)<=travel:
                        candidates.append((i,True))
                failure=False
                for i,outer in candidates:
                    b=self.case.bodies[i]
                    def clearance(h):
                        s=held(h)
                        d=b.read(s[0],s[1],self.cfg.a,i).d
                        return self.cfg.rho-d if outer else d
                    # A short quadratic hold can approach and recede between ticks.
                    opt=minimize_scalar(clearance,bounds=(0,dt),method='bounded',
                                        options={'xatol':1e-12})
                    if min(opt.fun,clearance(dt))<=0:
                        failure=True
                        h=opt.x
                        ss=held(h)
                        self.record(t+h,ss,self.scene(ss),cmd)
                        break
                if failure:
                    self.record(t+dt,end,rr,cmd)
                    self.status='boundary_violation'
                    return
            y,rs=end,rr
        self.record(self.cfg.horizon,y,rs,self.command(y,rs,True))
        self.status='arrived' if self.arrived(y)>=0 else 'timeout'

    def timing(self,capped):
        # Time both measured-input feedback and the complete simulated control
        # cycle (local sensing, guards, force, mass division and optional cap).
        # Exclude offline evaluation of unrelated bodies during locked motion.
        from .feedback import Lock
        for row in self.trace[::max(1,len(self.trace)//180)]:
            y=row[1:5]
            all_visible=lambda:self.visible(self.scene(y))
            lock=Lock(int(row[5]),int(row[6]),*row[7:10]) if row[5]>=0 else None
            def sense():
                if lock is None:
                    return all_visible()
                i=lock.index
                r=self.case.bodies[i].read(y[0],y[1],self.cfg.a,i)
                return self.visible([r])
            rs=sense()
            if not self.safety_for_timing(rs,lock):
                continue
            def evaluate(readings):
                margin,new=switch_margin(y,readings,lock,self.case.goal,self.cfg,self.method)
                next_lock=new if margin>=0 else lock
                if lock is not None and next_lock is None:
                    readings=all_visible()
                fx,fy=force(y,readings,next_lock,self.case.goal,self.cfg,self.method)
                ax,ay=fx/self.cfg.mass,fy/self.cfg.mass
                magnitude=hypot(ax,ay)
                if capped and magnitude>self.cfg.brake:
                    scale=self.cfg.brake/magnitude
                    ax,ay=ax*scale,ay*scale
                return ax,ay
            start=perf_counter_ns()
            for _ in range(8):
                evaluate(rs)
            self.control_ns+=perf_counter_ns()-start
            start=perf_counter_ns()
            for _ in range(8):
                evaluate(sense())
            self.cycle_ns+=perf_counter_ns()-start
            self.control_calls+=8

    def safety_for_timing(self,rs,lock):
        return all(r.d>0 for r in rs) and (not lock or self.method=='no_outer' or
                    next(r.d for r in rs if r.index==lock.index)<self.cfg.rho)
