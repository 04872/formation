from dataclasses import asdict, dataclass
from itertools import combinations
from math import hypot, inf
from random import Random
from .geometry import Body


@dataclass(frozen=True)
class Config:
    mass: float = 1.
    kp: float = 3.
    kd: float = 2.
    gain: float = 5.
    radius: float = .34
    margin: float = .06
    rho: float = .30
    d0: float = 1.5
    rated: float = 2.
    brake: float = 8.
    sensor: float = 12.
    daf_gain: float = 8.
    e1: float = .30
    e2: float = .60
    pos_tol: float = .04
    vel_tol: float = .06
    horizon: float = 45.

    @property
    def a(self):
        return self.radius+self.margin


@dataclass(frozen=True)
class Case:
    name: str
    bodies: tuple
    initial: tuple
    goal: tuple
    gate: tuple = ()  # (x, lower y, upper y) on the inflated boundaries
    seed: int | None = None


def circle(x, y, r):
    return Body('circle', x, y, r, r)


def ellipse(x, y, rx, ry):
    return Body('ellipse', x, y, rx, ry)


def maps():
    slow = (ellipse(0., 0., .65, 2.6),)
    cases = [
        Case('circle_offset', (circle(0, 0, 1.),), (-3.5,.18,0.,0.), (3.,0.)),
        Case('ellipse_high', (ellipse(0,0,2.,.72),), (-4.,.22,0.,0.), (3.6,0.)),
        Case('ellipse_low', slow, (-3.3,.16,0.,0.), (2.8,0.)),
        Case('backside', slow, (-2.7,-.12,0.,0.), (1.48,0.)),
        Case('flat_face', (Body('flat',0.,0.,.65,.8,1.8),), (-3.4,.18,0.,0.), (2.6,0.)),
        Case('near_inward', (circle(0,0,1.),), (-1.49,0.,1.85,.12), (3.,.4)),
        Case('near_slow', slow, (-1.13,0.,.18,.10), (2.,.1)),
        Case('staggered', tuple(ellipse(x,y,.47,1.05) for x,ys in
             [(0.,(-2.5,2.)),(3.2,(-.4,4.1)),(6.4,(-2.5,2.))] for y in ys),
             (-3.,1.4,.2,0.), (9.,.3)),
        Case('narrow', (circle(0,1.75,.72),circle(0,-1.75,.72)),
             (-3.4,.15,.5,0.), (3.5,-.1), (0.,-.63,.63)),
        Case('two_faces', (Body('flat',0.,0.,.52,.62,2.0),
                           Body('flat',3.4,0.,.52,.62,3.5)), (-3.,.12,0.,0.), (5.5,0.)),
        Case('short_budget', (ellipse(0.,0.,.22,.95),), (-.71,0.,0.,0.), (.99,0.)),
        Case('overlap', (circle(0,1.62,.55),circle(.25,-1.62,.55)),
             (-3.,.65,.3,-.1), (3.,.5)),
    ]
    for seed in range(11, 21):
        rng = Random(seed)
        bodies = tuple(circle(x+rng.uniform(-.27,.27), y+rng.uniform(-.32,.32),
                              rng.uniform(.35,.57)) for x in (0.,3.8,7.6)
                       for y in (-4.,0.,4.))
        cases.append(Case(f'forest_{seed}', bodies, (-3.,rng.uniform(-1.8,1.8),.3,0.),
                          (10.5,rng.uniform(-1.5,1.5)),seed=seed))
    return cases


def geometry_audit(case, cfg):
    # Separation of physical bounding boxes is a lower bound on separation
    # of the bodies. For two disks the center-distance result is exact.
    bounds = []
    for b,c in combinations(case.bodies, 2):
        if b.shape == c.shape == 'circle':
            gap = hypot(b.x-c.x,b.y-c.y)-b.rx-c.rx
        else:
            bx,by=b.extents()
            cx,cy=c.extents()
            gap=hypot(max(0.,abs(b.x-c.x)-bx-cx),max(0.,abs(b.y-c.y)-by-cy))
        bounds.append(gap-2*cfg.a)
    nearest = lambda xy: min(b.read(*xy,cfg.a,i).d for i,b in enumerate(case.bodies))
    goal_d, start_d = nearest(case.goal), nearest(case.initial[:2])
    gap=min(bounds, default=inf)
    assert gap>2*max(cfg.rho,cfg.e2) and goal_d>cfg.rho and start_d>0, case.name
    # At the left axial critical point: offset radius of curvature = ry^2/rx+a.
    mu_kappa = None
    if len(case.bodies)==1 and case.goal[1]==case.bodies[0].y:
        b=case.bodies[0]
        mu=case.goal[0]-b.x+b.rx+cfg.a
        mu_kappa=0. if b.shape=='flat' else mu/(b.ry**2/b.rx+cfg.a)
    return dict(**asdict(case),pair_gap_lower=None if not bounds else gap,
                goal_d=goal_d,start_d=start_d,axial_mu_kappa=mu_kappa)
