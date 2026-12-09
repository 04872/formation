import math
from time import perf_counter

import numpy as np

from formation.bary_prune.curve_cbs import CurveCBS
from formation.bary_prune.curve_conflict import Conflict
from formation.bary_prune.curve_lattice import Lattice, Primitive
from formation.bary_prune.search import NumericalAmbiguity


def _lattice():
    # Primitive 0 describes a complete circle; primitive 1 waits at the same
    # state. Its midpoint collides with agent 1, but the wait is safe.
    nodes = np.array([(0., 0., 0.), (0., 1., 0.), (3., 0., 0.), (4., 0., 0.)])
    motions = [Primitive(0, 0, math.pi, 2*math.pi, 0, 0, 0, 1),
               Primitive(0, 0, 0, 0, 0, 0, 0, 1),
               Primitive(1, 1, 0, 0, 0, 1, 0, 1),
               Primitive(1, 1, 0, 0, 0, 1, 0, 1),
               Primitive(2, 2, 0, 0, 3, 0, 0, 1),
               Primitive(2, 3, 1, 0, 3, 0, 0, 1),
               Primitive(3, 3, 0, 0, 4, 0, 0, 1)]
    outgoing = [[0, 1], [2, 3], [4, 5], [6]]
    incoming = [[0, 1], [2, 3], [4], [5, 6]]
    return Lattice(nodes, motions, outgoing, incoming, [1, 2, 4, 6], {}, 1.)


def _solver(grouped=True):
    return CurveCBS(_lattice(), np.array([(0, 0), (0, 1), (3, 0)]),
                    [0, 1, 2], [0, 1, 3], 0.1, 0.1,
                    perf_counter() + 10, grouped=grouped)


def test_collision_replans_same_endpoint_primitive():
    for grouped in (False, True):
        solver = _solver(grouped)
        status, paths, T = solver.solve(max_T=1)
        assert status == 'success' and T == 1
        assert paths == [[1], [2], [5]]
        assert solver.s['ct_expanded'] >= 1
        assert solver.checker.check([solver.lattice.primitives[p[0]] for p in paths]) is None


def test_numerically_unresolved_node_does_not_hide_same_horizon_solution():
    solver = _solver()
    class Checker:
        def check(self, motions):
            if motions[0] is solver.lattice.primitives[0] and motions[1] is solver.lattice.primitives[2]:
                return Conflict('collision', .5, (0, 1))
            if motions[0] is solver.lattice.primitives[1]:
                raise NumericalAmbiguity()
            return None
    solver.checker = Checker()
    status, paths, T = solver.solve(max_T=1)
    assert status == 'success' and T == 1
    assert paths == [[0], [3], [5]]
    assert solver.s['ct_numerically_unresolved'] == 1


def test_unresolved_shorter_horizon_cannot_claim_optimality():
    solver = _solver()
    class Checker:
        def check(self, motions):
            raise NumericalAmbiguity()
    solver.checker = Checker()
    assert solver.solve(max_T=2) == ('numerically_unresolved', None, None)


def test_interior_affine_projection_preserves_safe_same_endpoint_action():
    nodes = np.array([(0., 0., 0.), (0., 3., 0.), (3., 0., 0.), (3., 3., 0.)])
    motions = [Primitive(0, 0, math.pi, 2*math.pi, 0, 0, 0, 1),
               Primitive(0, 0, 0, 0, 0, 0, 0, 1),
               Primitive(1, 1, 0, 0, 0, 3, 0, 1),
               Primitive(2, 2, 0, 0, 3, 0, 0, 1),
               Primitive(3, 3, 0, 0, 3, 3, 0, 1)]
    lat = Lattice(nodes, motions, [[0, 1], [2], [3], [4]],
                  [[0, 1], [2], [3], [4]], [1, 2, 3, 4], {}, 1.)
    solver = CurveCBS(lat, nodes[:, :2], range(4), range(4), .1, .1, perf_counter()+10)
    solver._paths, solver._layers = {}, {}
    paths = ((0,), (2,), (3,), (4,))
    conflict = solver.checker.check([motions[p[0]] for p in paths])
    assert conflict.kind == 'affine' and 0 < conflict.time < 1
    bans = solver.split((frozenset(),)*4, paths, 1, 1, conflict)
    assert bans == [(0, frozenset({(1, -1, 0)}))]
    safe_paths = ((1,), (2,), (3,), (4,))
    assert solver.checker.check([motions[p[0]] for p in safe_paths]) is None
    assert any((1, -1, safe_paths[i][0]) not in forbidden for i, forbidden in bans)


def test_high_order_interior_split_preserves_waits_with_same_endpoints():
    from formation.bary_prune.ebc_cbs import EBCCBS

    # The midpoint reproduces the archived eight-car geometry at layer 14.
    xy = np.array([(5, 1.5), (5, 2.5), (6, 2), (6, 3), (7, 1.5),
                   (7, 2.5), (8, 2), (8, 3)])
    offsets = np.zeros_like(xy)
    offsets[6, 0] = offsets[7, 1] = -.5
    yaws = np.arctan2(-offsets[:, 0], offsets[:, 1])
    nodes = np.column_stack((xy, yaws))
    motions = []
    for i, (x, y, yaw) in enumerate(nodes):
        speed = math.pi * np.linalg.norm(offsets[i])
        motions.extend((Primitive(i, i, speed, 2*math.pi, x, y, yaw, 1),
                        Primitive(i, i, 0, 0, x, y, yaw, 1)))
    edges = [[2*i, 2*i+1] for i in range(8)]
    waits = tuple(range(1, 16, 2))
    lat = Lattice(nodes, motions, edges, edges, waits, {}, 1.)
    solver = EBCCBS(lat, xy-xy.mean(axis=0), range(8), range(8), .23, .1,
                    perf_counter()+10, polyline=False, grouped=True)
    paths = tuple((2*i,) for i in range(8))
    cf = solver._check(tuple(p[0] for p in paths))
    assert 0 < cf.time < 1 and cf.dual is not None
    assert np.linalg.matrix_rank(cf.dual, tol=1e-7) == 2
    np.testing.assert_allclose(solver.checker.design.T @ cf.dual, 0., atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(cf.dual, axis=1).sum(), 1.)
    count = solver.checker.cone_solves
    bans = solver._affine_split((frozenset(),)*8, paths, 1, 1, cf)
    assert solver.checker.cone_solves == count
    assert solver.s['point_dual_enlarged_splits'] == 1
    assert all((1, -1, paths[i][0]) in side for i, side in bans)
    assert solver._check(waits) is None
    assert any((1, -1, waits[i]) not in side for i, side in bans)
