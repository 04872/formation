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
