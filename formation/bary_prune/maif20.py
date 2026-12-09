"""AAMAS 2020 CBS-M and SWARM-MAPF adapted to synchronized primitives.

Li et al., Moving Agents in Formation in Congested Environments, sections
5.1--5.3: https://www.ifaamas.org/Proceedings/aamas2020/pdfs/p726.pdf
The original graph has reversible point moves. Here edges are directed robot
primitives and pair collisions use the same continuous disk test as EBCCBS.
Consequently the paper's completeness proof for iterative goal updating does
not automatically transfer to this lattice.
"""
from collections import Counter
from heapq import heappop, heappush
from itertools import count
from math import prod
from time import perf_counter
import numpy as np

from .ebc_cbs import EBCCBS
from .search import NumericalAmbiguity


def _deviation(points, desired):
    delta = np.asarray(points) - np.asarray(desired)
    return float(np.abs(delta - np.median(delta, axis=0)).sum())


class CBSM(EBCCBS):
    def __init__(self, *args, hard=False, grouped=False, **kwargs):
        # External CBS-M uses no affine checker; provide a valid placeholder
        # solely because EBCCBS constructs one unconditionally.
        if not hard:
            args = (args[0], np.array([[0., 0.], [1., 0.], [0., 1.]])) + args[2:]
        super().__init__(*args, grouped=grouped, **kwargs)
        self.hard = hard
        self.desired = self.lattice.nodes[list(self.goals), :2].copy()
        self._deviations = {}

    def _check(self, ids):
        if self.hard:
            return super()._check(ids)
        if ids not in self._checks:
            from .curve_conflict import Conflict
            self._checks[ids] = next((Conflict('collision', 1., (i, j))
                                      for i, j in self.pairs if self._contact(ids[i], ids[j])), None)
        return self._checks[ids]

    def _dev(self, ids):
        if ids not in self._deviations:
            self._deviations[ids] = _deviation(
                [self.lattice.nodes[self.lattice.primitives[p].end, :2] for p in ids], self.desired)
        return self._deviations[ids]

    def _pair_split(self, constraints, paths, bound, step, agents):
        if self.hard:
            return super()._pair_split(constraints, paths, bound, step, agents)
        lat = self.lattice
        actions = [paths[i][step-1] for i in agents]
        ends = [lat.primitives[p].end for p in actions]
        if ends[0] == ends[1]:
            return [(i, frozenset((step, -1, p) for p in lat.incoming[v]))
                    for i, v in zip(agents, ends)]
        return [(i, frozenset({(step, -1, p)})) for i, p in zip(agents, actions)]

    def _rank(self, routes, bound):
        paths = self._pad(routes, bound)
        hit = set()
        dev = _deviation(self.lattice.nodes[list(self.starts), :2], self.desired)
        for ids in zip(*paths):
            hit.update((i, j) for i, j in self.pairs if self._contact(ids[i], ids[j]))
            dev += self._dev(ids)
        return len(hit), dev

    def _low(self, i, bans, bound, routes, root=False):
        lat = self.lattice
        dist = self.reverse[i]
        start, goal = self.starts[i], self.goals[i]
        if not np.isfinite(dist[start]):
            return None
        last = max((t for t, _, _ in bans), default=0)
        horizon = max(last, bound) + len(lat.nodes)
        serial = count()
        # State has a unique best lexicographic collision/deviation label.
        startstate = (0, start)
        labels = {startstate: (0, 0.)}
        parent = {startstate: None}
        active = {}
        open_heap, future, focal = [], [], []
        def add(state, label):
            token = next(serial)
            active[state] = token
            t, u = state
            f = t + dist[u]
            heappush(open_heap, (f, token, state))
            heappush(future, (f, token, state, label))
        add(startstate, (0, 0.))
        def cost(t, pid):
            if root:
                return (0, 0.)
            ids = [r[t-1] if t <= len(r) else lat.wait[self.goals[j]]
                   for j, r in enumerate(routes)]
            ids[i] = pid
            collision = sum(self._contact(pid, ids[j]) for j in range(len(ids)) if j != i)
            return collision, self._dev(tuple(ids))
        while active:
            self.clock()
            while open_heap and active.get(open_heap[0][2]) != open_heap[0][1]:
                heappop(open_heap)
            if not open_heap:
                break
            fmin = open_heap[0][0]
            focal_bound = max(bound, fmin) if not root else fmin
            while future and future[0][0] <= focal_bound:
                f, token, st, label = heappop(future)
                if active.get(st) == token:
                    heappush(focal, (label, f, -st[0], token, st))
            while focal and active.get(focal[0][4]) != focal[0][3]:
                heappop(focal)
            if not focal:
                raise RuntimeError('empty focal list with nonempty OPEN')
            _, _, _, token, state = heappop(focal)
            del active[state]
            t, u = state
            self.s['low_expanded'] += 1
            if u == goal and t >= bound and all((k, -1, lat.wait[goal]) not in bans for k in range(t+1, last+1)):
                path = []
                while parent[state] is not None:
                    state, pid = parent[state]
                    path.append(pid)
                path.reverse()
                while path and path[-1] == lat.wait[goal]:
                    path.pop()
                return tuple(path)
            if t >= horizon:
                continue
            for pid in lat.outgoing[u]:
                v = lat.primitives[pid].end
                ns = t+1, v
                if (t+1, -1, pid) in bans or not np.isfinite(dist[v]):
                    continue
                a, b = cost(t+1, pid)
                new = labels[state][0]+a, labels[state][1]+b
                if ns not in labels or new < labels[ns]:
                    labels[ns] = new
                    parent[ns] = state, pid
                    add(ns, new)
        return None

    def _search(self, max_T):
        lat = self.lattice
        empty = (frozenset(),) * len(self.starts)
        roots = []
        for i in range(len(self.starts)):
            if not np.isfinite(self.reverse[i][self.starts[i]]):
                return 'unreachable_single', None, None
            roots.append(self._low(i, empty[i], 0, (), root=True))
        routes = tuple(roots)
        bound = max(map(len, routes))
        self.root_bound = bound
        limit = prod([len(lat.nodes)] * len(routes))-1 if max_T is None else max_T
        if any(self._check(tuple(lat.wait[u] for u in states)) for states in (self.starts, self.goals)):
            return 'infeasible', None, None
        serial = count()
        queue = []
        def push(b, constraints, paths):
            collisions, deviation = self._rank(paths, b)
            heappush(queue, (b, collisions, deviation, next(serial), constraints, paths))
            self.s['ct_generated'] += 1
        push(bound, empty, routes)
        seen = {empty}
        while queue:
            self.clock()
            bound, _, _, _, constraints, routes = heappop(queue)
            if bound > limit:
                break
            self.s['ct_popped'] += 1
            paths = self._pad(routes, bound)
            for step, ids in enumerate(zip(*paths), 1):
                conflict = self._check(ids)
                if conflict is not None:
                    break
            else:
                return 'success', paths, bound
            self.s['ct_expanded'] += 1
            self.s[conflict.kind+'_splits'] += 1
            branches = (self._pair_split(constraints, paths, bound, step, conflict.agents)
                        if conflict.kind == 'collision' else
                        self._affine_split(constraints, paths, bound, step, conflict))
            for i, bans in branches:
                child = constraints[:i] + (constraints[i] | bans,) + constraints[i+1:]
                if child in seen:
                    continue
                seen.add(child)
                self.s['replans'] += 1
                route = self._low(i, child[i], bound, routes)
                if route is not None:
                    new = routes[:i] + (route,) + routes[i+1:]
                    push(max(bound, len(route)), child, new)
        return 'infeasible', None, None


def _swarm(lat, template, starts, goals, epsilon, radius, deadline):
    """Paper phase I with w=1 and phase II with iterative goal updating."""
    from .ebc_low import reverse_distances
    starts, goals = tuple(starts), tuple(goals)
    stats = Counter()
    reverse = [reverse_distances(lat, g) for g in goals]
    if any(not np.isfinite(reverse[i][s]) for i, s in enumerate(starts)):
        return 'unreachable_single', None, None, stats
    bound = int(max(reverse[i][s] for i, s in enumerate(starts)))
    # Positions have a unique state in the polyline lattice.
    index = {(round(p[0], 9), round(p[1], 9)): i for i, p in enumerate(lat.nodes)}
    if len(index) != len(lat.nodes):
        raise ValueError('SWARM-MAPF requires a polyline lattice with unique positions')
    edges = [{lat.primitives[p].end: p for p in row} for row in lat.outgoing]
    def formation(leader, u):
        xy = lat.nodes[u, :2]
        offsets = lat.nodes[list(goals), :2] - lat.nodes[goals[leader], :2]
        nodes = tuple(index.get(tuple(np.round(xy + off, 9))) for off in offsets)
        return None if any(n is None for n in nodes) else nodes
    def transitions(a, b):
        ids = tuple(edges[x].get(y) for x, y in zip(a, b))
        if any(p is None for p in ids):
            return None
        # Disk collision test, consistent with the CBS-M phase.
        if any(solver._contact(ids[i], ids[j]) for i, j in solver.pairs):
            return None
        return ids
    solver = CBSM(lat, template, starts, goals, epsilon, radius, deadline, polyline=True)
    # Search each agent's length-bounded paths, minimizing blocked vertices,
    # then length. Counts include both endpoint vertices as in the paper.
    candidates = []
    for i, start in enumerate(starts):
        serial = count()
        blocked = int(formation(i, start) is None)
        queue = [(blocked, 0, next(serial), start, ())]
        best = {(0, start): blocked}
        while queue:
            solver.clock()
            val, t, _, u, path = heappop(queue)
            if val != best.get((t, u)):
                continue
            if u == goals[i]:
                candidates.append((val, t, i, path))
                break
            if t == bound:
                continue
            for pid in lat.outgoing[u]:
                v = lat.primitives[pid].end
                if t+1+reverse[i][v] > bound:
                    continue
                score = val + int(formation(i, v) is None)
                key = (t+1, v)
                if score < best.get(key, float('inf')):
                    best[key] = score
                    heappush(queue, (score, t+1, next(serial), v, path+(pid,)))
    if not candidates:
        return 'unreachable_single', None, None, stats
    blocked, length, leader, actions = min(candidates)
    leader_nodes = [starts[leader]] + [lat.primitives[p].end for p in actions]
    formations = [formation(leader, u) for u in leader_nodes]
    # A translated state may be valid while the translated primitive is not.
    # Such transitions are congested; paper's four-neighbor graph cannot have
    # this extra condition, whereas obstacle-filtered primitive graphs can.
    open_edge = [formations[k] is not None and formations[k+1] is not None
                 and transitions(formations[k], formations[k+1]) is not None
                 for k in range(length)]
    stats.update({'leader': leader, 'leader_length': length, 'leader_blocked': blocked})
    result = [tuple() for _ in starts]
    current, k = starts, 0
    while True:
        solver.clock()
        if k == length and current == goals:
            return 'success', tuple(result), len(result[0]), stats
        if formations[k] == current and k < length and open_edge[k]:
            ids = transitions(formations[k], formations[k+1])
            result = [p+(pid,) for p, pid in zip(result, ids)]
            stats['open_steps'] += 1
            current = formations[k+1]
            k += 1
            continue
        # The next nonblocked configuration ends the next congested segment.
        # Failed goals are removed and the path is repartitioned from k.
        target = k if formations[k] is not None and current != formations[k] else k+1
        while True:
            while target < length and formations[target] is None:
                target += 1
            if target > length:
                return 'infeasible', None, None, stats
            target_nodes = goals if target == length else formations[target]
            sub = CBSM(lat, template, current, target_nodes, epsilon, radius, deadline, polyline=True)
            status, paths, _ = sub.solve()
            stats.update(sub.s)
            stats['cbs_calls'] += 1
            if status == 'success':
                result = [p+q for p, q in zip(result, paths)]
                current, k = target_nodes, target
                break
            if status not in ('infeasible', 'unreachable_single'):
                return status, None, None, stats
            if target == length:
                return status, None, None, stats
            stats['goal_updates'] += 1
            target += 1


def solve_maif(method, lat, template, starts, goals, epsilon, radius, deadline):
    """Return (status, paths, makespan, counters); deadline is perf_counter time."""
    if method not in ('native20', 'swarm20', 'A', 'B'):
        raise ValueError('unknown MAiF method')
    try:
        if method == 'swarm20':
            return _swarm(lat, template, starts, goals, epsilon, radius, deadline)
        solver = CBSM(lat, template, starts, goals, epsilon, radius, deadline,
                      polyline=True, hard=method in ('A', 'B'), grouped=method == 'B', point_dual=False)
        status, paths, horizon = solver.solve()
        return status, paths, horizon, solver.s
    except TimeoutError:
        return 'timeout', None, None, Counter()
    except NumericalAmbiguity:
        return 'numerically_unresolved', None, None, Counter()
