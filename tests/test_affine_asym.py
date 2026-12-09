"""Regressions specific to asymmetric four-member conflict splitting."""

import numpy as np

from formation.bary_prune.affine_asym import AffineAsymCBS
from formation.bary_prune.curve_conflict import Conflict
from formation.bary_prune.curve_lattice import build_lattice


def make_solver(template, anchor_vertices=False):
    lat = build_lattice([0., 5., 0., 5.], [], [], 1., 1., .1, polyline=True)
    starts = tuple(range(len(template)))
    return AffineAsymCBS(lat, template, starts, starts, .10, .1, float('inf'),
                         anchor_vertices=anchor_vertices)


def test_conditional_fit_sees_all_directions_and_distributes_four_errors():
    r = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    solver = make_solver(r)
    choices = r[-1] + [[.3, 0.], [.5, 0.], [0., -.5], [.3, .3]]
    assert solver._incompatible((0, 1, 2, 3), r[:3], choices).tolist() == [False, True, True, True]


def test_collinear_quartet_requires_all_affine_dependences():
    r = np.array([[0., 0.], [1., 0.], [2., 0.], [3., 0.], [0., 1.]])
    solver = make_solver(r)
    # The incorrectly placed third anchor already makes a fit impossible.
    fixed = r[:3].copy()
    fixed[2, 1] = 2.
    choices = np.array([[3., 0.], [3., 1.], [3., 2.]])
    assert solver._incompatible((0, 1, 2, 3), fixed, choices).all()
    assert solver._incompatible((0, 1, 2, 3), r[:3], choices).tolist() == [False, True, True]


def test_only_fourth_branch_expands_with_action_anchors():
    r = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    for vertex_anchors in (False, True):
        solver = make_solver(r, vertex_anchors)
        lat = solver.lattice
        lookup = {tuple(x[:2]): i for i,x in enumerate(lat.nodes)}
        vertices = [lookup[p] for p in [(1.,1.), (2.,1.), (1.,2.), (3.,2.)]]
        compatible = lookup[2.,2.]
        other_bad = lookup[2.,3.]
        current = tuple((lat.wait[v],) for v in vertices)
        solver.layers = lambda *args: (((), (vertices[-1], compatible, other_bad)), ())
        branches = solver._affine_split((frozenset(),)*4, current, 1, 1,
                                        Conflict('affine', 1., (0,1,2,3)))
        for i, bans in branches[:3]:
            expected = lat.incoming[vertices[i]] if vertex_anchors else current[i]
            assert bans == {(1,-1,p) for p in expected}
        assert branches[3][1] == {(1,-1,p) for v in (vertices[-1], other_bad) for p in lat.incoming[v]}
