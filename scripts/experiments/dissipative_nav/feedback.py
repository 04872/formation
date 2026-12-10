"""Second-order feedback in SI units. The policy takes local sensor readings only."""
from dataclasses import dataclass
from math import hypot, sqrt


METHODS = ('daf','normal','minimal','full','no_outer','fixed')
ACTIVE = {'minimal','full','no_outer','fixed'}


@dataclass(frozen=True)
class Lock:
    index: int
    sigma: int
    B: float
    va: float
    Uin: float


def potential(state, goal, cfg):
    return .5*cfg.kp*((state[0]-goal[0])**2+(state[1]-goal[1])**2)


def energy(state, goal, cfg):
    return potential(state, goal, cfg)+.5*cfg.mass*(state[2]**2+state[3]**2)


def velocities(state, r):
    vx,vy = state[2:4]
    return vx*r.nx+vy*r.ny, -vx*r.ny+vy*r.nx


def support(goal, r):
    return (goal[0]-r.cx)*r.nx+(goal[1]-r.cy)*r.ny


def candidate(state, r, goal, cfg, method):
    u=potential(state,goal,cfg)
    rhat=hypot(goal[0]-r.cx+cfg.a*r.nx,goal[1]-r.cy+cfg.a*r.ny)-cfg.a
    B=u-.5*cfg.kp*rhat*rhat
    budget=cfg.kp*cfg.a*cfg.rho if method=='fixed' else B
    # Outside the geometric entry set B can be negative; never activate there.
    va=min(cfg.rated,sqrt(max(0.,budget)/cfg.mass))
    _, vt=velocities(state,r)
    lock=Lock(r.index,1 if vt>=0 else -1,B,va,u)
    return min(cfg.rho/2-r.d, -support(goal,r), va-hypot(*state[2:4])), lock


def switch_margin(state, readings, lock, goal, cfg, method):
    if lock is not None:
        r=next(r for r in readings if r.index==lock.index)
        return min(support(goal,r)-cfg.rho/2,lock.Uin-lock.B/4-energy(state,goal,cfg)), None
    if method not in ACTIVE or not readings:
        return -1., None
    nearest=min(readings,key=lambda r:r.d)
    # The closest body suffices for entry because the bands are disjoint.
    return candidate(state,nearest,goal,cfg,method)


class OutsideDomain(Exception):
    pass


def force(state, readings, lock, goal, cfg, method):
    vx,vy=state[2:4]
    fx,fy=-cfg.kd*vx,-cfg.kd*vy
    if lock is not None:
        r=next(r for r in readings if r.index==lock.index)
        if r.d<=0 or (method!='no_outer' and r.d>=cfg.rho):
            raise OutsideDomain
        vn,_=velocities(state,r)
        normal=cfg.gain*max(0.,1/r.d-1/cfg.rho)*max(0.,-vn)
        if method!='no_outer' and vn>0:
            normal-=cfg.gain*(1/(cfg.rho-r.d)-1/cfg.rho)*vn
        tangent=lock.sigma*cfg.kd*lock.va
        return fx+normal*r.nx-tangent*r.ny, fy+normal*r.ny+tangent*r.nx
    fx-=cfg.kp*(state[0]-goal[0])
    fy-=cfg.kp*(state[1]-goal[1])
    speed=hypot(vx,vy)
    if method=='daf':
        if readings:
            r=min(readings,key=lambda r:r.d)
            if r.d<=0:
                raise OutsideDomain
            if r.d<cfg.e2:
                if r.d<cfg.e1:
                    gain=1/r.d
                else:
                    w=(r.d-cfg.e1)/(cfg.e2-cfg.e1)
                    gain=(1-w)**2*((1+2*w)/cfg.e1-w*(cfg.e2-cfg.e1)/cfg.e1**2)
                strength=-cfg.daf_gain*gain*velocities(state,r)[0]
                fx+=strength*r.nx
                fy+=strength*r.ny
        return fx,fy
    for r in readings:
        if r.d<=0:
            raise OutsideDomain
        vn,vt=velocities(state,r)
        s=max(0.,-vn)
        if not s:
            continue
        D=cfg.gain*max(0.,1/r.d-1/cfg.d0)
        if method!='minimal' and r.cone_cos is not None:
            gamma=max(0.,(s/speed-r.cone_cos)/(1-r.cone_cos))
            ell=s*s/(2*cfg.brake)
            D+=cfg.gain*gamma*ell/r.d*max(0.,1/r.d-1/(cfg.d0+ell))
        scale=(1 if vt>=0 else -1)/max(cfg.rated,speed)
        fx+=D*s*(r.nx+scale*vy)
        fy+=D*s*(r.ny-scale*vx)
    return fx,fy
