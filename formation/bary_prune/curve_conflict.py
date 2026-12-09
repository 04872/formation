"""Certified continuous-time formation and pair separation on unicycle arcs.

The chord bounds use the acceleration of each primitive, so subdivision proves
whole intervals; only a pointwise violation is returned as a conflict.
"""
from dataclasses import dataclass
from itertools import combinations, islice

import clarabel
import numpy as np
from scipy.sparse import csc_matrix

from .search import NumericalAmbiguity


@dataclass(frozen=True)
class Conflict:
    kind: str
    time: float
    agents: tuple
    weights: np.ndarray | None = None
    direction: np.ndarray | None = None
    dual: np.ndarray | None = None

    def split_agents(self, point_dual):
        if self.weights is not None and self.direction is not None:
            return self.agents
        if point_dual and self.dual is not None:
            return tuple(map(int, np.flatnonzero(self.dual.any(axis=1))))
        return ()

    def scores(self, agent, offsets):
        if self.weights is not None:
            return self.weights[agent] * (offsets @ self.direction)
        return offsets @ self.dual[agent]


class CurveChecker:
    def __init__(self, template, epsilon, radius, *, point_dual=True):
        self.design = np.column_stack((np.ones(len(template)), np.asarray(template, float)))
        self.n = len(template)
        if np.linalg.matrix_rank(self.design) != 3:
            raise ValueError('template must span the affine plane')
        self.epsilon = float(epsilon)
        self.radius = float(radius)
        self.point_dual = point_dual
        self.projector = np.eye(self.n) - self.design @ np.linalg.pinv(self.design)
        self.weights = None
        self.circuits = []
        self.cone_solves = 0
        self.circuit_conflicts = 0
        self.solver = None
        if self.n > 4:
            for ids in islice(combinations(range(self.n), 4), 35):
                _, _, vt = np.linalg.svd(self.design[list(ids)].T, full_matrices=True)
                weights = np.zeros(self.n)
                weights[list(ids)] = vt[-1] / np.abs(vt[-1]).sum()
                self.circuits.append((ids, weights))
        if self.n == 4:
            _, _, vt = np.linalg.svd(self.design.T, full_matrices=True)
            self.weights = vt[-1] / np.abs(vt[-1]).sum()
        self.tol = 1e-10

    def _fit(self, points):
        """Return a certified primal fit, or a strictly separating dual."""
        centered = points - points[0]
        coeff = np.linalg.lstsq(self.design, centered, rcond=None)[0]
        err = np.linalg.norm(centered - self.design @ coeff, axis=1).max()
        if err <= self.epsilon - self.tol:
            return coeff, err, None
        n = self.n
        matrix = np.zeros((n, 3, 7))
        matrix[:, 0, -1] = -1
        matrix[:, 1, :3] = self.design
        matrix[:, 2, 3:6] = self.design
        rhs = np.zeros((n, 3))
        rhs[:, 1:] = centered
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.tol_gap_abs = settings.tol_feas = settings.tol_gap_rel = 1e-10
        if self.solver is None:
            self.solver = clarabel.DefaultSolver(csc_matrix((7, 7)), np.eye(7)[-1],
                csc_matrix(matrix.reshape(-1, 7)), rhs.ravel(),
                [clarabel.SecondOrderConeT(3) for _ in range(n)], settings)
        else:
            self.solver.update(b=rhs.ravel())
        self.cone_solves += 1
        result = self.solver.solve()
        if result.x is None or result.z is None:
            raise NumericalAmbiguity('affine cone solver did not return primal and dual')
        coeff = np.asarray(result.x[:6]).reshape(2, 3).T
        err = np.linalg.norm(centered - self.design @ coeff, axis=1).max()
        dual = self.projector @ np.asarray(result.z).reshape(n, 3)[:, 1:]
        scale = np.linalg.norm(dual, axis=1).sum()
        lower = abs(np.sum(dual * centered)) / scale if scale > 1e-15 else 0.
        if lower > self.epsilon + self.tol:
            dual *= np.sign(np.sum(dual * centered)) / scale
            return None, None, dual
        if err <= self.epsilon - self.tol:
            return coeff, err, None
        raise NumericalAmbiguity('affine feasibility lies within numerical tolerance')

    def _split_dual(self, dual, centered):
        # Solver roundoff can give uninvolved members tiny nonzero weights.
        # Removing a row changes equilibrium, so certify the reduced witness anew.
        keep = np.linalg.norm(dual, axis=1) > 1e-8
        if not keep.all() and keep.any():
            design = self.design[keep]
            rows = dual[keep] - design @ (np.linalg.pinv(design) @ dual[keep])
            scale = np.linalg.norm(rows, axis=1).sum()
            if scale > 1e-15 and np.sum(rows * centered[keep]) > scale * (self.epsilon + 1e-9):
                reduced = np.zeros_like(dual)
                reduced[keep] = rows / scale
                return reduced
        return dual

    def check(self, motions, *, include_pairs=True):
        motions = tuple(motions)
        if len(motions) != self.n:
            raise ValueError('one primitive per template member is required')
        dt = float(motions[0].dt)
        if dt < 0 or any(abs(float(m.dt) - dt) > 1e-12 for m in motions):
            raise ValueError('primitives must have the same nonnegative duration')
        accel = np.array([abs(float(m.v) * float(m.w)) for m in motions])
        pairs = tuple(combinations(range(self.n), 2)) if include_pairs else ()
        cache = {}

        # Equal angular rates rotate their weighted accelerations together.
        if self.weights is not None:
            groups = {}
            for weight, m in zip(self.weights, motions):
                w = float(m.w)
                groups[w] = groups.get(w, 0j) + weight * float(m.v) * w * np.exp(1j * float(m.yaw))
            weighted_accel = sum(abs(z) for z in groups.values())

        def point(t):
            if t in cache:
                return cache[t]
            xy = np.array([np.asarray(m.pose(t), float)[:2] for m in motions])
            if not np.isfinite(xy).all():
                raise NumericalAmbiguity('nonfinite primitive position')
            for i, j in pairs:
                distance = np.linalg.norm(xy[i] - xy[j])
                if distance < 2 * self.radius - self.tol:
                    return Conflict('collision', t, (i, j))
            if self.weights is not None:
                delta = self.weights @ (xy - xy[0])
                residual = np.linalg.norm(delta)
                if residual > self.epsilon + self.tol:
                    agents = tuple(range(self.n))
                    return Conflict('affine', t, agents, self.weights.copy(), delta / residual)
                fit = residual
            elif self.n == 3:
                fit = 0.
            else:
                centered = xy - xy[0]
                for ids, weights in self.circuits:
                    delta = weights @ centered
                    residual = np.linalg.norm(delta)
                    if residual > self.epsilon + self.tol:
                        self.circuit_conflicts += 1
                        return Conflict('affine', t, ids, weights.copy(), delta / residual)
                _, fit, dual = self._fit(xy)
                if dual is not None:
                    return Conflict('affine', t, tuple(range(self.n)),
                                    dual=self._split_dual(dual, centered) if self.point_dual else None)
            cache[t] = xy, fit
            return cache[t]

        pending = [(0., dt)]
        count = 0
        while pending:
            a, b = pending.pop()
            count += 1
            if count > 100000:
                raise NumericalAmbiguity('continuous curve subdivision limit')
            pa = point(a)
            if isinstance(pa, Conflict):
                return pa
            pb = point(b)
            if isinstance(pb, Conflict):
                return pb
            xa, fa = pa
            xb, fb = pb
            h = b - a
            beta = accel * h * h / 8
            pairs_safe = True
            for i, j in pairs:
                r0, dr = xa[i] - xa[j], (xb[i] - xb[j]) - (xa[i] - xa[j])
                denom = dr @ dr
                s = np.clip(-(r0 @ dr) / denom, 0., 1.) if denom else 0.
                lower = np.linalg.norm(r0 + s * dr) - beta[i] - beta[j]
                if lower <= 2 * self.radius + self.tol:
                    pairs_safe = False
                    break
            if self.weights is not None:
                affine_safe = max(fa, fb) + weighted_accel * h * h / 8 <= self.epsilon - self.tol
            elif self.n == 3:
                affine_safe = True
            else:
                affine_safe = max(fa, fb) + max(beta) <= self.epsilon - self.tol
            if pairs_safe and affine_safe:
                continue
            mid = (a + b) / 2
            if mid == a or mid == b or h <= max(1e-12, dt * 1e-12):
                raise NumericalAmbiguity('continuous curve touches or approaches a constraint boundary')
            pm = point(mid)
            if isinstance(pm, Conflict):
                return pm
            pending.extend(((mid, b), (a, mid)))
        return None
