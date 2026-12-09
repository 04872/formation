"""Common continuous Ackermann model and rectangular-body certificates.

The reference is the rear axle. Speeds are constant per primitive; a turn
integrates the bicycle model exactly. Touching is treated as a collision.
"""
from dataclasses import dataclass
from itertools import combinations
import math

import numpy as np

from .curve_conflict import Conflict, CurveChecker
from .search import NumericalAmbiguity


@dataclass(frozen=True)
class Vehicle:
    front: float = 2.0 / 7
    rear: float = 1.0 / 7
    width: float = 2.0 / 7
    radius: float = 0.5
    max_speed: float = 2.5 / 7

    @property
    def duration(self):
        return math.pi * self.radius / (2 * self.max_speed)

    @property
    def reach(self):
        return math.hypot(max(self.front, self.rear), self.width / 2)


def _rect(pose, car):
    x, y, a = pose
    u = np.array([math.cos(a), math.sin(a)])
    v = np.array([-u[1], u[0]])
    center = np.array([x, y]) + (car.front-car.rear)/2*u
    return center, u, v, (car.front+car.rear)/2, car.width/2


def _gap(a, b):
    ca, ua, va, la, wa = a
    cb, ub, vb, lb, wb = b
    d = cb-ca
    return max(abs(d@axis) - la*abs(ua@axis) - wa*abs(va@axis)
               - lb*abs(ub@axis) - wb*abs(vb@axis)
               for axis in (ua, va, ub, vb))


def _speed(m, car):
    return abs(m.v) + abs(m.w)*car.reach


def continuous_pair(a, b, car=Vehicle(), clock=lambda: None):
    """Return collision time or None, proving separation over the interval.

    At each midpoint a fixed separating axis plus a Hausdorff motion bound
    certifies the full interval. Boundary contact that cannot be resolved at
    numerical precision raises NumericalAmbiguity rather than passing.
    """
    if abs(a.dt-b.dt) > 1e-12:
        raise ValueError('primitive durations differ')
    stack = [(0., float(a.dt))]
    bound = _speed(a, car) + _speed(b, car)
    count = 0
    while stack:
        clock()
        lo, hi = stack.pop()
        t = (lo+hi)/2
        gap = _gap(_rect(a.pose(t), car), _rect(b.pose(t), car))
        if gap <= 0:
            return t
        if gap > bound*(hi-lo)/2 + 1e-10:
            continue
        count += 1
        if count > 100000 or hi-lo <= max(1e-10, a.dt*1e-10):
            raise NumericalAmbiguity('rectangle contact boundary unresolved')
        stack.extend(((lo,t),(t,hi)))
    return None


def obstacle_clear(m, bounds, circles, boxes, car=Vehicle(), clock=lambda: None):
    """Prove a complete swept rectangle stays inside bounds and clear of obstacles."""
    xmin,xmax,ymin,ymax = bounds
    # Obstacles outside the rear axle's entire reachable disk plus body reach
    # cannot meet the swept body and need no recursive narrow-phase checks.
    reach = abs(m.v)*m.dt + car.reach
    circles = [(x,y,r) for x,y,r in circles
               if math.hypot(x-m.x,y-m.y) <= reach+r]
    boxes = [(x0,x1,y0,y1) for x0,x1,y0,y1 in boxes
             if math.hypot(max(x0-m.x,0.,m.x-x1),
                           max(y0-m.y,0.,m.y-y1)) <= reach]
    stack = [(0., float(m.dt))]
    count = 0
    while stack:
        clock()
        lo,hi = stack.pop()
        t=(lo+hi)/2
        r=_rect(m.pose(t), car)
        c,u,v,l,w=r
        ex=l*abs(u[0])+w*abs(v[0]); ey=l*abs(u[1])+w*abs(v[1])
        gaps=[c[0]-ex-xmin, xmax-c[0]-ex, c[1]-ey-ymin, ymax-c[1]-ey]
        for x0,x1,y0,y1 in boxes:
            other=(np.array([(x0+x1)/2,(y0+y1)/2]),np.array([1.,0.]),np.array([0.,1.]),(x1-x0)/2,(y1-y0)/2)
            gaps.append(_gap(r,other))
        for x,y,rad in circles:
            d=np.array([x,y])-c
            dx=max(abs(d@u)-l,0.); dy=max(abs(d@v)-w,0.)
            gaps.append(math.hypot(dx,dy)-rad)
        gap=min(gaps)
        if gap <= 0:
            return False
        if gap > _speed(m,car)*(hi-lo)/2 + 1e-10:
            continue
        count += 1
        if count > 100000 or hi-lo <= max(1e-10,m.dt*1e-10):
            raise NumericalAmbiguity('obstacle contact boundary unresolved')
        stack.extend(((lo,t),(t,hi)))
    return True


class AckChecker:
    def __init__(self, template, epsilon, car=Vehicle(), clock=lambda: None, *, point_dual=True):
        self.affine=CurveChecker(template, epsilon, 0., point_dual=point_dual)
        self.car=car
        self.clock=clock

    def check(self, motions, *, include_pairs=True):
        if include_pairs:
            for i,j in combinations(range(len(motions)),2):
                t=continuous_pair(motions[i], motions[j], self.car, self.clock)
                if t is not None:
                    return Conflict('collision', t, (i,j))
        return self.affine.check(motions, include_pairs=False)


def build_ack_lattice(case, deadline=float('inf'), car=Vehicle()):
    """Build the shared four-heading Ackermann primitive graph for a case."""
    from time import perf_counter
    from .curve_lattice import Lattice, Primitive
    spacing=float(case['spacing'])
    if not math.isclose(spacing, car.radius, abs_tol=1e-10):
        raise ValueError('spacing must equal turning radius')
    bounds=case['bounds']; circles=case['circles']; boxes=case['boxes']
    xmin,xmax,ymin,ymax=bounds
    nodes=[]; lookup={}
    def clock():
        if perf_counter() >= deadline:
            raise TimeoutError
    for ix in range(math.ceil(xmin/spacing), math.floor(xmax/spacing)+1):
        for iy in range(math.ceil(ymin/spacing), math.floor(ymax/spacing)+1):
            for h in range(4):
                clock()
                x,y,yaw=ix*spacing,iy*spacing,h*math.pi/2
                p=Primitive(-1,-1,0.,0.,x,y,yaw,car.duration)
                if obstacle_clear(p,bounds,circles,boxes,car,clock):
                    lookup[ix,iy,h]=len(nodes); nodes.append((x,y,yaw))
    primitives=[]; outgoing=[[] for _ in nodes]; incoming=[[] for _ in nodes]; wait=[-1]*len(nodes)
    dirs=((1,0),(0,1),(-1,0),(0,-1))
    def add(start,end,v,w):
        x,y,yaw=nodes[start]
        p=Primitive(start,end,v,w,x,y,yaw,car.duration)
        if v and not obstacle_clear(p,bounds,circles,boxes,car,clock):
            return None
        pid=len(primitives); primitives.append(p); outgoing[start].append(pid); incoming[end].append(pid)
        return pid
    for (ix,iy,h), start in lookup.items():
        clock()
        wait[start]=add(start,start,0.,0.)
        dx,dy=dirs[h]
        for sign in (-1,1):
            end=lookup.get((ix+sign*dx,iy+sign*dy,h))
            if end is not None:
                add(start,end,sign*spacing/car.duration,0.)
            for turn in (-1,1):
                hh=(h+turn)%4; ex,ey=dirs[hh]
                end=lookup.get((ix+sign*(dx+ex),iy+sign*(dy+ey),hh))
                if end is not None:
                    add(start,end,sign*car.max_speed,turn*math.pi/(2*car.duration))
    return Lattice(nodes,primitives,outgoing,incoming,wait,lookup,spacing)


def case_nodes(lattice, poses):
    result=[]
    for x,y,yaw in poses:
        h=round(yaw/(math.pi/2)) % 4
        if abs(math.remainder(yaw-h*math.pi/2,2*math.pi)) > 1e-8:
            raise ValueError('case heading must be a multiple of 90 degrees')
        result.append(lattice.node(x,y,h))
    return result


def validate_trajectories(case, lattice, trajectories, epsilon, deadline=float('inf'), car=Vehicle()):
    """Certify dynamics, endpoints, static obstacles, bodies and affine error."""
    from time import perf_counter
    def clock():
        if perf_counter() >= deadline:
            raise TimeoutError
    starts=case_nodes(lattice,case['starts']); goals=case_nodes(lattice,case['goals'])
    if len(trajectories)!=len(starts) or len({len(p) for p in trajectories})!=1:
        return False, 'trajectory shape'
    states=list(starts)
    checker=AckChecker(case['template'],epsilon,car,clock)
    for step in zip(*trajectories):
        motions=[]
        for i,pid in enumerate(step):
            clock()
            if not isinstance(pid,(int,np.integer)) or not 0<=pid<len(lattice.primitives):
                return False, 'invalid primitive'
            p=lattice.primitives[pid]
            if p.start != states[i]:
                return False, 'disconnected primitive'
            if not obstacle_clear(p,case['bounds'],case['circles'],case['boxes'],car,clock):
                return False, 'obstacle collision'
            motions.append(p); states[i]=p.end
        conflict=checker.check(motions)
        if conflict is not None:
            return False, conflict.kind
    if states != goals:
        return False, 'wrong goal'
    if not trajectories[0]:
        conflict=checker.check([lattice.primitives[lattice.wait[u]] for u in starts])
        if conflict is not None:
            return False, conflict.kind
    return True, 'ok'


def solve_ours(case, epsilon, deadline, lattice=None, *, max_T=None, point_dual=True):
    """Run EBC with rectangle body constraints on the common primitive graph."""
    from time import perf_counter
    from .ebc_cbs import EBCCBS
    t0=perf_counter()
    try:
        if lattice is None:
            lattice=build_ack_lattice(case,deadline)
        starts=case_nodes(lattice,case['starts']); goals=case_nodes(lattice,case['goals'])
        class AckEBCCBS(EBCCBS):
            def __init__(self):
                super().__init__(lattice,case['template'],starts,goals,epsilon,0.,deadline,
                                 polyline=False,three=True,grouped=True,affine_mc=False,
                                 point_dual=point_dual)
                self.checker=AckChecker(case['template'],epsilon,clock=self.clock,point_dual=point_dual)
            def _contact(self,a,b):
                key=(min(a,b),max(a,b))
                if key not in self._pairs:
                    self._pairs[key]=continuous_pair(lattice.primitives[a],lattice.primitives[b],clock=self.clock) is not None
                return self._pairs[key]
        solver=AckEBCCBS()
        status, paths, makespan=solver.solve(max_T)
        metrics=dict(solver.s)
        metrics['elapsed_s']=perf_counter()-t0
        return {'status':status,'trajectories':paths,'makespan':makespan,'metrics':metrics}
    except TimeoutError:
        return {'status':'timeout','trajectories':None,'makespan':None,'metrics':{'elapsed_s':perf_counter()-t0}}
    except NumericalAmbiguity as exc:
        return {'status':'numerically_unresolved','trajectories':None,'makespan':None,'metrics':{'elapsed_s':perf_counter()-t0,'reason':str(exc)}}


def _trajectory_metrics(case, lattice, trajectories, epsilon=None, deadline=float('inf'), car=Vehicle(), samples_per_action=32):
    """Certify geometry once and independently test both affine thresholds.

    Affine maximum bounds enclose the continuous-time minimax fitting error.
    SCMP AD/CD use arithmetic mean of headings normalized to [0, 2*pi),
    then shortest absolute angular difference in [0, pi]. CD includes self
    pairs and is divided by n*n. Layer metrics use each discrete state once;
    sampled metrics use each of the equally spaced samples once (endpoints
    included). All averages are in radians and metres.
    """
    from time import perf_counter
    import clarabel
    from scipy.sparse import csc_matrix
    def clock():
        if perf_counter() >= deadline:
            raise TimeoutError
    starts=case_nodes(lattice,case['starts']); goals=case_nodes(lattice,case['goals'])
    if len(trajectories)!=len(starts) or not trajectories or len({len(p) for p in trajectories})!=1:
        return {'safe':False,'reason':'trajectory shape','pass_e010':None,'pass_e023':None}
    states=list(starts)
    steps=list(zip(*trajectories))
    if not steps:
        steps=[tuple(lattice.wait[u] for u in starts)]
    motion_steps=[]
    for ids in steps:
        motions=[]
        for i,pid in enumerate(ids):
            clock()
            if not isinstance(pid,(int,np.integer)) or not 0<=pid<len(lattice.primitives):
                return {'safe':False,'reason':'invalid primitive','pass_e010':None,'pass_e023':None}
            p=lattice.primitives[pid]
            if p.start!=states[i]:
                return {'safe':False,'reason':'disconnected primitive','pass_e010':None,'pass_e023':None}
            if not obstacle_clear(p,case['bounds'],case['circles'],case['boxes'],car,clock):
                return {'safe':False,'reason':'obstacle collision','pass_e010':None,'pass_e023':None}
            motions.append(p); states[i]=p.end
        for i,j in combinations(range(len(motions)),2):
            if continuous_pair(motions[i],motions[j],car,clock) is not None:
                return {'safe':False,'reason':'body collision','pass_e010':None,'pass_e023':None}
        motion_steps.append(motions)
    if states!=goals:
        return {'safe':False,'reason':'wrong goal','pass_e010':None,'pass_e023':None}
    template=np.asarray(case['template'],float); n=len(template)
    checkers=[CurveChecker(template,e,0.) for e in (.10,.23)]
    passes=[True,True]
    for motions in motion_steps:
        for i,checker in enumerate(checkers):
            if passes[i] is False:
                continue
            try:
                conflict=checker.check(motions,include_pairs=False)
                if conflict is not None:
                    passes[i]=False
            except NumericalAmbiguity:
                passes[i]=None
    checker=checkers[0]; design=checker.design; proj=checker.projector
    solver=None
    if n>4:
        matrix=np.zeros((n,3,7)); matrix[:,0,-1]=-1
        matrix[:,1,:3]=design; matrix[:,2,3:6]=design
        settings=clarabel.DefaultSettings(); settings.verbose=False
        settings.tol_gap_abs=settings.tol_feas=settings.tol_gap_rel=1e-10
        solver=clarabel.DefaultSolver(csc_matrix((7,7)),np.eye(7)[-1],
            csc_matrix(matrix.reshape(-1,7)),np.zeros(3*n),
            [clarabel.SecondOrderConeT(3) for _ in range(n)],settings)
    def fit_bounds(xy):
        if n==3:
            return 0.,0.
        if n==4:
            v=float(np.linalg.norm(checker.weights@(xy-xy[0])))
            return max(0.,v-1e-10),v+1e-10
        centered=xy-xy[0]
        rhs=np.zeros((n,3)); rhs[:,1:]=centered; solver.update(b=rhs.ravel())
        result=solver.solve()
        if result.x is None or result.z is None:
            raise NumericalAmbiguity('affine metric solver failed')
        coeff=np.asarray(result.x[:6]).reshape(2,3).T
        upper=float(np.linalg.norm(centered-design@coeff,axis=1).max())
        dual=proj@np.asarray(result.z).reshape(n,3)[:,1:]
        scale=np.linalg.norm(dual,axis=1).sum()
        lower=abs(float(np.sum(dual*centered)))/scale if scale>1e-15 else 0.
        return max(0.,lower-1e-9),upper+1e-9
    lower=0.; upper=0.; ads=[]; cds=[]; layer_ads=[]; layer_cds=[]
    for si,motions in enumerate(motion_steps):
        accel=max(abs(m.v*m.w) for m in motions)
        highs=[]
        for k in range(samples_per_action+1):
            clock()
            t=motions[0].dt*k/samples_per_action
            poses=np.array([m.pose(t) for m in motions]); xy=poses[:,:2]
            lo,hi=fit_bounds(xy); lower=max(lower,lo); highs.append(hi)
            if si and k==0:
                continue
            yaws=np.mod(poses[:,2],2*math.pi)
            mean=float(np.mean(yaws))
            ad=float(np.abs(np.angle(np.exp(1j*(yaws-mean)))).mean())
            d=xy[:,None,:]-xy[None,:,:]-(template[:,None,:]-template[None,:,:])
            cd=float(np.linalg.norm(d,axis=2).sum()/(n*n))
            ads.append(ad); cds.append(cd)
            if k==0 or (k==samples_per_action and len(trajectories[0])>0):
                layer_ads.append(ad); layer_cds.append(cd)
        h=motions[0].dt/samples_per_action
        upper=max(upper,max(highs)+accel*h*h/8)
    return {'safe':True,'reason':'ok','pass_e010':passes[0],'pass_e023':passes[1],
            'affine_max_lower':lower,'affine_max_upper':upper,
            'ad_sample_mean_rad':float(np.mean(ads)),'cd_sample_mean_m':float(np.mean(cds)),
            'ad_layer_mean_rad':float(np.mean(layer_ads)),
            'cd_layer_mean_m':float(np.mean(layer_cds)),
            'duration_s':len(trajectories[0])*car.duration}


def trajectory_metrics(case, lattice, trajectories, epsilon=None, deadline=float('inf'), car=Vehicle(), samples_per_action=32):
    try:
        return _trajectory_metrics(case,lattice,trajectories,epsilon,deadline,car,samples_per_action)
    except NumericalAmbiguity as exc:
        return {'safe':None,'reason':str(exc),'pass_e010':None,'pass_e023':None,
                'affine_max_lower':None,'affine_max_upper':None}
