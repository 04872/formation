"""Continuous-width policy, discrete-width comparison, and closed-loop recorder."""
from dataclasses import replace
from math import hypot
import numpy as np

from ..dissipative_nav.feedback import OutsideDomain, candidate, energy, force, support, velocities
from ..dissipative_nav.simulate import Run, COLUMNS

VARIABLE = ('continuous', 'no_diagonal')
FIELDS = COLUMNS + ('rho', 's', 'q', 'zone_width', 'closing_force', 'diagonal_power',
                    'wx', 'projection_x', 'projection_y', 'width_source')


class WidthRun(Run):
    def local_scale(self, state, rs, index):
        rho = self.cfg.rho
        # Only distances of nonlocked bodies are needed. -2 means out of range,
        # -1 means the goal is the closest competing object.
        return min([(3*rho, -2), (hypot(state[0]-self.case.goal[0], state[1]-self.case.goal[1]), -1)]
                   + [(r.d, r.index) for r in rs if r.index != index and r.d <= 3*rho])

    def second_range(self, state, rs):
        goal_d = hypot(state[0]-self.case.goal[0], state[1]-self.case.goal[1])
        distances = sorted([goal_d]+[r.d for r in rs if r.d <= self.cfg.sensor])
        return distances[1] if len(distances)>1 else float('inf')

    def margin(self, state, rs):
        cfg, goal = self.cfg, self.case.goal
        readings = self.visible(rs)
        if self.lock is None:
            if not readings:
                return -1., None
            # The new entry condition implies that the lock candidate is unique
            # and nearest. The discrete method must detect *any* original entry.
            if self.method == 'reset':
                return max((candidate(state,r,goal,cfg,'full') for r in readings),
                           key=lambda pair:pair[0])
            r = min(readings, key=lambda b:b.d)
            score, lock = candidate(state,r,goal,cfg,'full')
            if self.method in VARIABLE:
                s,_ = self.local_scale(state,readings,r.index)
                score = min(score,s-3*r.d)
            return score,lock
        r = rs[self.lock.index]
        exit_d = r.d if self.method in VARIABLE else cfg.rho/2
        score = min(support(goal,r)-exit_d, self.lock.Uin-self.lock.B/4-energy(state,goal,cfg))
        if self.method == 'reset':
            score = max(score, cfg.rho-self.second_range(state,rs))
        return score,None

    def toggle(self,t,y,rs):
        if self.method == 'reset':
            z = self.second_range(y,rs)
            if z <= self.cfg.rho+1e-10:
                if self.lock:
                    self.events[-1].update(abort_s=t)
                self.resets.append((t,self.cfg.rho,z/2))
                self.cfg = replace(self.cfg,rho=z/2)
                self.lock = None
                if self.margin(y,rs)[0]<0:
                    return
        super().toggle(t,y,rs)

    def diagonal(self,state,r,q):
        w,vt = velocities(state,r)
        if q<=0:
            raise OutsideDomain
        H = self.cfg.gain*max(0.,1/q-1/self.cfg.rho)
        plus,minus = max(0.,w+vt),max(0.,w-vt)
        return H*(plus+minus), H*(plus-minus), -H*(plus*plus+minus*minus)

    def feedback(self,state,rs):
        u,v = force(state,self.visible(rs),self.lock,self.case.goal,self.cfg,'full')
        if self.lock and self.method=='continuous':
            r = rs[self.lock.index]
            s,_ = self.local_scale(state,rs,r.index)
            normal,tangent,_ = self.diagonal(state,r,s-2*r.d)
            u -= normal*r.nx-tangent*r.ny
            v -= normal*r.ny+tangent*r.nx
        return u,v

    def safety(self,rs):
        gap = super().safety(rs)
        if self.lock and self.method=='continuous':
            r = rs[self.lock.index]
            xy = (r.cx+r.d*r.nx,r.cy+r.d*r.ny)
            s,_ = self.local_scale(xy,rs,r.index)
            gap = min(gap,s-2*r.d)
        return gap

    def extra_hold_violation(self, held, dt, travel, start_readings, end_readings):
        if self.lock is None or self.method!='continuous':
            return None
        i = self.lock.index
        def gap(state, rs):
            return self.local_scale(state,rs,i)[0]-2*rs[i].d
        start = gap(held(0.),start_readings)
        end = gap(held(dt),end_readings)
        if start > 3*travel:
            return None
        # Each competing clearance is Lipschitz. Certify safe intervals
        # recursively, including changes of the closest competing object.
        stack = [(0.,dt,start,end)]
        speed_bound = hypot(*held(0.)[2:])+dt*self.cfg.brake
        while stack:
            left,right,ql,qr = stack.pop()
            if ql<=0:
                return left
            if qr<=0:
                return right
            if min(ql,qr)>1.5*speed_bound*(right-left):
                continue
            mid=(left+right)/2
            state=held(mid)
            qm=gap(state,self.scene(state))
            if mid==left or mid==right:
                raise ArithmeticError('cannot resolve moving boundary during hold')
            stack.extend([(mid,right,qm,qr),(left,mid,ql,qm)])
        return None

    def record(self,t,y,rs,command):
        super().record(t,y,rs,command)
        extra = (np.nan,)*9
        if self.lock:
            r = rs[self.lock.index]
            s,source = self.local_scale(y,rs,r.index)
            q = s-2*r.d
            R,power = 0.,0.
            if self.method=='continuous' and q>0:
                R,_,power=self.diagonal(y,r,q)
            extra=(s,q,min(self.cfg.rho,s/2),R,power,velocities(y,r)[0],r.cx,r.cy,source)
        self.trace[-1] += (self.cfg.rho,*extra)

    def __init__(self,case,cfg,method):
        super().__init__(case,cfg,method)
        self.resets=[]
