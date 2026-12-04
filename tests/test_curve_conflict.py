import math
from dataclasses import dataclass

import numpy as np
import pytest

from formation.bary_prune.curve_conflict import CurveChecker
from formation.bary_prune.search import NumericalAmbiguity


@dataclass
class Arc:
    x: float
    y: float
    yaw: float = 0.
    v: float = 0.
    w: float = 0.
    dt: float = 2 * math.pi

    def pose(self, t):
        if self.w == 0:
            return np.array([self.x + self.v * t * math.cos(self.yaw),
                             self.y + self.v * t * math.sin(self.yaw), self.yaw])
        return np.array([self.x + self.v / self.w * (math.sin(self.yaw + self.w * t) - math.sin(self.yaw)),
                         self.y + self.v / self.w * (math.cos(self.yaw) - math.cos(self.yaw + self.w * t)),
                         self.yaw + self.w * t])


def test_identical_endpoints_can_violate_affine_constraint_inside_arc():
    template = np.array([[0., 0.], [10., 0.], [0., 10.], [10., 10.]])
    motions = [Arc(*p) for p in template]
    motions[0] = Arc(*template[0], v=1., w=1.)
    conflict = CurveChecker(template, .1, .1).check(motions)
    assert conflict.kind == 'affine'
    assert 0 < conflict.time < 2 * math.pi
    xy = np.array([m.pose(conflict.time)[:2] for m in motions])
    assert np.linalg.norm(conflict.weights @ xy) > .1
    np.testing.assert_allclose(conflict.weights @ xy / np.linalg.norm(conflict.weights @ xy), conflict.direction)


def test_curve_collision_between_safe_endpoints():
    template = np.array([[0., 0.], [0., 2.], [10., 0.]])
    motions = [Arc(*p) for p in template]
    motions[0] = Arc(*template[0], v=1., w=1.)
    conflict = CurveChecker(template, 1., .1).check(motions)
    assert conflict.kind == 'collision'
    assert conflict.agents == (0, 1)
    assert 0 < conflict.time < 2 * math.pi


def test_common_arc_acceleration_cancels_in_affine_residual():
    template = np.array([[0., 0.], [10., 0.], [0., 10.], [10., 10.]])
    motions = [Arc(*p, v=1., w=1.) for p in template]
    assert CurveChecker(template, 1e-6, .1).check(motions) is None


def test_five_member_cone_dual_proves_infeasibility():
    template = np.array([[0., 0.], [10., 0.], [0., 10.], [10., 10.], [5., 5.]])
    motions = [Arc(*p, dt=1.) for p in template]
    motions[-1] = Arc(5., 6., dt=1.)
    checker = CurveChecker(template, .1, .1)
    checker.circuits = []  # Exercise the full-team cone fallback.
    conflict = checker.check(motions)
    assert conflict.kind == 'affine'
    assert conflict.agents == tuple(range(5))
    assert conflict.weights is None
    assert checker.cone_solves == 1


def test_five_member_primal_fit_certifies_safe_interval():
    template = np.array([[0., 0.], [10., 0.], [0., 10.], [10., 10.], [5., 5.]])
    motions = [Arc(*p, v=.1, w=.2, dt=1.) for p in template]
    assert CurveChecker(template, .1, .1).check(motions) is None


def test_collision_boundary_is_not_reported_as_safe():
    template = np.array([[0., 0.], [1., 0.], [0., 2.]])
    motions = [Arc(*p, dt=0.) for p in template]
    with pytest.raises(NumericalAmbiguity):
        CurveChecker(template, .1, .5).check(motions)


@pytest.mark.parametrize('n', [6, 8])
def test_multi_member_four_point_certificate_before_cone(n):
    template = np.array([[float(i % 4) * 10, float(i // 4) * 10] for i in range(n)])
    motions = [Arc(*p, dt=1.) for p in template]
    motions[2] = Arc(template[2, 0], template[2, 1] + 2., dt=1.)
    checker = CurveChecker(template, .1, .1)
    conflict = checker.check(motions)
    assert conflict.kind == 'affine'
    assert len(conflict.agents) == 4
    assert checker.circuit_conflicts == 1
    assert checker.cone_solves == 0
    xy = np.array([m.pose(conflict.time)[:2] for m in motions])
    assert np.linalg.norm(conflict.weights @ xy) > .1
    assert set(np.flatnonzero(conflict.weights)) <= set(conflict.agents)
    np.testing.assert_allclose(checker.design.T @ conflict.weights, 0, atol=1e-12)


def test_cone_solver_is_reused_for_repeated_primal_fits():
    template = np.array([[0., 0.], [10., 0.], [0., 10.], [10., 10.], [5., 5.]])
    points = np.array([[-.0651791153, -.0174717292], [10.1663723991, .065914775],
                       [-.1641397295, 9.9994796736], [9.9376536259, 10.0148631523],
                       [4.8391812216, 5.0241771877]])
    checker = CurveChecker(template, .1, .1)
    assert checker._fit(points)[2] is None
    solver = checker.solver
    assert checker._fit(points)[2] is None
    assert checker.solver is solver
    assert checker.cone_solves == 2
