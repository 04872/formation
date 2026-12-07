from time import perf_counter

import numpy as np

from formation.bary_prune.curve_lattice import Lattice, Primitive
from formation.bary_prune.ebc_low import ebc_search


def lattice():
    # Two routes from 0 to 2: 0->2 and 0->1->2.
    nodes = np.array([(0., 0., 0.), (1., 0., 0.), (2., 0., 0.)])
    edges = [(0, 0), (1, 1), (2, 2), (0, 2), (0, 1), (1, 2)]
    primitives = [Primitive(a, b, 0., 0., 0., 0., 0., 1.) for a, b in edges]
    return Lattice(nodes, primitives, [[0, 3, 4], [1, 5], [2]],
                   [[0], [1, 4], [2, 3, 5]], [0, 1, 2], {}, 1.)


def search(bans=(), bound=2, penalty=lambda t, p: 0):
    return ebc_search(lattice(), 0, 2, frozenset(bans), bound, penalty, perf_counter()+10)


def test_goal_wait_conflicts_influence_bounded_path():
    path, stats = search(penalty=lambda t, p: int(t == 2 and p == 2))
    assert path in ((0, 3), (4, 5))
    assert not stats['over_bound_searches']


def test_goal_wait_constraint_after_bound_forces_later_arrival():
    path, stats = search(bans=[(3, -1, 2)])
    assert len(path) == 3
    assert stats['over_bound_searches'] == 1


def test_no_bounded_path_falls_back_to_shortest():
    path, stats = search(bans=[(1, -1, 3), (2, -1, 3), (2, -1, 5)], bound=2)
    assert len(path) == 3
    assert stats['over_bound_expanded'] > 0


def test_goal_wait_ban_at_bound_needs_departure_or_delayed_arrival():
    path, stats = search(bans=[(2, -1, 2)])
    assert path in ((0, 3), (4, 5))
    assert not stats['over_bound_searches']
