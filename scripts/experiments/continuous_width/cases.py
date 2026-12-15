"""Maps where an already active robot meets a shrinking lateral clearance."""
from dataclasses import replace
from math import hypot
from random import Random

from ..dissipative_nav.cases import Body, Case, Config, circle, ellipse, maps

CFG = replace(Config(), rho=.6)
# Axial gap measured *after* inflation.
def pinch(name,gap,radius=.32,height=-1.25,side=1, second=False):
    wall=Body('flat',0.,0.,.65,.8,2.)
    xwall=-(wall.rx+CFG.a)
    pin=circle(xwall-gap-radius-CFG.a,side*height,radius)
    bodies=(wall,pin)
    if second:
        bodies += (circle(xwall-gap-radius-CFG.a,side*(height-1.7),radius),)
    # Midline gate across the horizontal opening at the height of the first pin.
    return Case(name,bodies,(xwall-.14,side*.28,0.,-side*.45),(2.,0.))


def cases():
    result=[('archive',c) for c in maps()]
    for gap in (.08,.12,.20,.32,.48,.72,1.30):
        result.append(('gap_sweep',pinch(f'gap_{round(100*gap):03d}',gap)))
    for seed in range(10):
        rng=Random(241215+seed)
        result.append(('random_pinch',pinch(f'pinch_{seed:02d}',rng.uniform(.10,.65),
                        rng.uniform(.22,.45),rng.uniform(-1.5,-.8),rng.choice((-1,1)))))
    result.append(('two_pins',pinch('two_pins',.28,.24,-.75,second=True)))
    # Target inside the original outer band, while strictly outside the body.
    for distance in (.09,.22,.40):
        result.append(('near_goal',Case(f'goal_{round(distance*100):02d}',
                       (ellipse(0.,0.,.60,1.40),),(-1.12,0.,0.,.15),(1.+distance,0.))))
    return result


def lower_gap(b,c):
    if b.shape==c.shape=='circle':
        return hypot(b.x-c.x,b.y-c.y)-b.rx-c.rx-2*CFG.a
    bx,by=b.extents()
    cx,cy=c.extents()
    return hypot(max(0.,abs(b.x-c.x)-bx-cx),max(0.,abs(b.y-c.y)-by-cy))-2*CFG.a
