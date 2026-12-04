"""Directed state lattice for disk-shaped differential-drive robots.

The grid is anchored at the world origin, so translated formations whose
translations are integer multiples of ``spacing`` share the same nodes.
Collision checks conservatively enclose each swept arc by midpoint disks.
"""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Primitive:
    start: int
    end: int
    v: float
    w: float
    x: float
    y: float
    yaw: float
    dt: float

    def pose(self, t: float) -> np.ndarray:
        """Exactly integrate the constant body-frame twist for ``t`` seconds."""
        t = float(t)
        if not 0.0 <= t <= self.dt:
            raise ValueError("time must be within the primitive duration")
        angle = self.yaw + self.w * t
        if abs(self.w) < 1e-14:
            x = self.x + self.v * t * math.cos(self.yaw)
            y = self.y + self.v * t * math.sin(self.yaw)
        else:
            turn_radius = self.v / self.w
            x = self.x + turn_radius * (math.sin(angle) - math.sin(self.yaw))
            y = self.y - turn_radius * (math.cos(angle) - math.cos(self.yaw))
        return np.array((x, y, angle), dtype=float)


class Lattice:
    def __init__(self, nodes, primitives, outgoing, incoming, wait, lookup, spacing):
        self.nodes = np.asarray(nodes, dtype=float).reshape(-1, 3)
        self.primitives = primitives
        self.outgoing = outgoing
        self.incoming = incoming
        self.wait = wait
        self._lookup = lookup
        self.spacing = spacing

    def node(self, x: float, y: float, heading_index: int) -> int:
        """Return the state ID at a physical grid coordinate; raise KeyError if absent."""
        if heading_index not in range(4):
            raise ValueError("heading_index must be 0, 1, 2 or 3")
        ix, iy = round(x / self.spacing), round(y / self.spacing)
        if not (math.isclose(x, ix * self.spacing, abs_tol=1e-8, rel_tol=0.0)
                and math.isclose(y, iy * self.spacing, abs_tol=1e-8, rel_tol=0.0)):
            raise KeyError((x, y, heading_index))
        return self._lookup[(ix, iy, heading_index)]


def build_lattice(bounds, circles, boxes, spacing=0.5, dt=1.0, radius=0.13, *, polyline=False):
    """Build the collision-free lattice in ``(xmin,xmax,ymin,ymax)``.

    Circles are ``(cx, cy, radius)`` and boxes are
    ``(xmin, xmax, ymin, ymax)``. The conservative swept test divides each
    moving primitive into 32 intervals; every arc interval is contained in a
    disk centered on its midpoint with radius equal to half its arc length.
    Consequently it can reject tight but feasible paths, never certify a
    collision because of interpolation between samples. In polyline mode a
    position has a single state and four translation directions plus waiting.
    """
    xmin, xmax, ymin, ymax = map(float, bounds)
    spacing, dt, radius = float(spacing), float(dt), float(radius)
    if not (xmin < xmax and ymin < ymax and spacing > 0 and dt > 0 and radius >= 0):
        raise ValueError("invalid bounds, spacing, dt, or robot radius")
    circles = [tuple(map(float, c)) for c in circles]
    boxes = [tuple(map(float, b)) for b in boxes]
    if any(r < 0 for _, _, r in circles) or any(a > b or c > d for a, b, c, d in boxes):
        raise ValueError("invalid obstacle")

    def clear(x, y, margin):
        if x - margin <= xmin or x + margin >= xmax or y - margin <= ymin or y + margin >= ymax:
            return False
        for cx, cy, r in circles:
            if math.hypot(x - cx, y - cy) <= r + margin:
                return False
        for bx0, bx1, by0, by1 in boxes:
            dx = max(bx0 - x, 0.0, x - bx1)
            dy = max(by0 - y, 0.0, y - by1)
            if math.hypot(dx, dy) <= margin:
                return False
        return True

    lookup = {}
    nodes = []
    ix0, ix1 = math.ceil(xmin / spacing), math.floor(xmax / spacing)
    iy0, iy1 = math.ceil(ymin / spacing), math.floor(ymax / spacing)
    for ix in range(ix0, ix1 + 1):
        for iy in range(iy0, iy1 + 1):
            x, y = ix * spacing, iy * spacing
            if clear(x, y, radius):
                for h in range(1 if polyline else 4):
                    lookup[ix, iy, h] = len(nodes)
                    nodes.append((x, y, h * math.pi / 2))

    primitives = []
    outgoing = [[] for _ in nodes]
    incoming = [[] for _ in nodes]
    wait = [-1 for _ in nodes]
    dirs = ((1, 0), (0, 1), (-1, 0), (0, -1))

    def add(start, end, v, w, x, y, yaw):
        p = Primitive(start, end, v, w, x, y, yaw, dt)
        if v:
            count = 32
            margin = radius + abs(v) * dt / (2 * count)
            for k in range(count):
                pos = p.pose((k + 0.5) * dt / count)
                if not clear(pos[0], pos[1], margin):
                    return None
        pid = len(primitives)
        primitives.append(p)
        outgoing[start].append(pid)
        incoming[end].append(pid)
        return pid

    for (ix, iy, h), start in lookup.items():
        x, y, yaw = nodes[start]
        wait[start] = add(start, start, 0.0, 0.0, x, y, yaw)
        if polyline:
            for heading, (dx, dy) in enumerate(dirs):
                end = lookup.get((ix + dx, iy + dy, 0))
                if end is not None:
                    add(start, end, spacing / dt, 0., x, y, heading * math.pi / 2)
            continue
        for turn in (-1, 1):
            end_h = (h + turn) % 4
            add(start, lookup[ix, iy, end_h], 0.0, turn * math.pi / (2 * dt), x, y, yaw)
        dx, dy = dirs[h]
        end = lookup.get((ix + dx, iy + dy, h))
        if end is not None:
            add(start, end, spacing / dt, 0.0, x, y, yaw)
        for turn in (-1, 1):
            end_h = (h + turn) % 4
            ex, ey = dirs[end_h]
            end = lookup.get((ix + dx + ex, iy + dy + ey, end_h))
            if end is not None:
                add(start, end, math.pi * spacing / (2 * dt), turn * math.pi / (2 * dt), x, y, yaw)
    return Lattice(nodes, primitives, outgoing, incoming, wait, lookup, spacing)
