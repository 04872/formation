"""Exact nearest geometry for physical bodies, followed by a Euclidean disk offset."""
from dataclasses import dataclass
from math import cos, hypot, pi, sin, sqrt
from typing import NamedTuple

from scipy.optimize import brentq


class Reading(NamedTuple):
    index: int
    d: float
    nx: float
    ny: float
    cx: float
    cy: float
    cone_cos: float | None


@dataclass(frozen=True)
class Body:
    shape: str
    x: float
    y: float
    rx: float
    ry: float
    half_flat: float = 0.

    def extents(self):
        return self.rx, self.ry + self.half_flat

    def read(self, x, y, a, index):
        dx, dy = x-self.x, y-self.y
        ax, ay = abs(dx), abs(dy)
        if self.shape == 'circle':
            r = hypot(dx, dy)
            nx, ny = (dx/r, dy/r) if r else (1., 0.)
            d = r-self.rx-a
            cone = sqrt(1-((self.rx+a)/r)**2) if d > 0 else 0.
        else:
            # A vertical segment plus a quartic disk has straight sides. The
            # cap joins as x = rx - O(y^4), giving matching curvature zero.
            flat = self.half_flat
            cap_y = max(0., ay-flat)
            def cap(angle):
                c, s = cos(angle), sin(angle)
                if self.shape == 'ellipse':
                    return self.rx*c, self.ry*s, c/self.rx, s/self.ry
                scale = (c**4+s**4)**(-.25)
                return self.rx*c*scale, self.ry*s*scale, c**3/self.rx, s**3/self.ry
            if cap_y == 0.:
                px, py, nx, ny = self.rx, ay, 1., 0.
            elif ax == 0.:
                px, py, nx, ny = 0., flat+self.ry, 0., 1.
            else:
                def perpendicular(angle):
                    px, py, nx, ny = cap(angle)
                    return (ax-px)*ny-(cap_y-py)*nx
                angle = brentq(perpendicular, 0., pi/2, xtol=4e-15)
                px, py, nx, ny = cap(angle)
                py += flat
            length = hypot(nx, ny)
            nx, ny = nx/length, ny/length
            d = (ax-px)*nx + (ay-py)*ny - a
            nx *= 1 if dx >= 0 else -1
            ny *= 1 if dy >= 0 else -1
            cone = None
        return Reading(index, d, nx, ny, x-d*nx, y-d*ny, cone)

    def outline(self, offset, n=240):
        points = []
        # Trace the cap as a function of polar parameter; connect the two
        # endpoints of each straight side explicitly.
        for upper in (True, False):
            for i in range(n//2+1):
                angle = pi*i/(n//2) + (0 if upper else pi)
                c, s = cos(angle), sin(angle)
                exponent = 4 if self.shape == 'flat' else 2
                scale = (abs(c)**exponent+abs(s)**exponent)**(-1/exponent)
                nx, ny = c**(exponent-1)/self.rx, s**(exponent-1)/self.ry
                norm = hypot(nx, ny)
                points.append((self.x+self.rx*c*scale+offset*nx/norm,
                               self.y+self.ry*s*scale+(1 if upper else -1)*self.half_flat+
                               offset*ny/norm))
        return points+[points[0]]
