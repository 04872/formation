"""Makespan CBS for synchronized directed motion primitives."""
from collections import Counter, deque
from heapq import heappop, heappush
from itertools import count
from math import prod
from time import perf_counter

import numpy as np

from . import certificate
from .curve_conflict import CurveChecker
from .group_split import _make_bans
from .search import NumericalAmbiguity


class CurveCBS:
    def __init__(self, lattice, template, starts, goals, epsilon, radius, deadline, grouped=True,
                 *, point_dual=True):
        self.lattice = lattice
        self.template = np.asarray(template, dtype=float)
        self.starts = tuple(map(int, starts))
        self.goals = tuple(map(int, goals))
        self.epsilon = float(epsilon)
        self.deadline = deadline
        self.grouped = grouped
        self.point_dual = point_dual
        self.checker = CurveChecker(self.template, epsilon, radius, point_dual=grouped and point_dual)
        self.s = Counter()
        self.reverse = [self._distances(g) for g in self.goals]
        self.basis = certificate.prepare(self.template)

    def clock(self):
        if perf_counter() >= self.deadline:
            raise TimeoutError

    def _distances(self, goal):
        lat = self.lattice
        d = [len(lat.nodes) + 1] * len(lat.nodes)
        d[goal] = 0
        queue = deque([goal])
        while queue:
            u = queue.popleft()
            for pid in lat.incoming[u]:
                v = lat.primitives[pid].start
                if d[v] > d[u] + 1:
                    d[v] = d[u] + 1
                    queue.append(v)
        return d

    def plan(self, i, bans, T):
        key = (i, bans)
        if key in self._paths:
            return self._paths[key]
        self.s['replans' if bans else 'initial_plans'] += 1
        lat = self.lattice
        dist = self.reverse[i]
        goal = self.goals[i]
        serial = count()
        # Prefer progress towards the goal among equal-length alternatives.
        def proximity(u):
            return float(np.linalg.norm(lat.nodes[u, :2] - lat.nodes[goal, :2]))
        queue = [(dist[self.starts[i]], proximity(self.starts[i]), 0, next(serial), self.starts[i])]
        parent = {(0, self.starts[i]): None}
        result = None
        while queue:
            self.clock()
            _, _, nk, _, u = heappop(queue)
            k = -nk
            if k == T:
                if u == goal:
                    result = []
                    state = (k, u)
                    while parent[state] is not None:
                        prev, pid = parent[state]
                        result.append(pid)
                        state = prev
                    result = tuple(reversed(result))
                    break
                continue
            for pid in lat.outgoing[u]:
                p = lat.primitives[pid]
                v = p.end
                h = k + 1
                if (h, -1, pid) in bans or (h, v) in parent or h + dist[v] > T:
                    continue
                parent[h, v] = ((k, u), pid)
                heappush(queue, (h + dist[v], proximity(v), -h, next(serial), v))
        self._paths[key] = result
        return result

    def layers(self, i, bans, T):
        """States and primitive IDs lying on a complete constrained route."""
        key = (i, bans)
        if key in self._layers:
            return self._layers[key]
        forward = self._forward_states(i, bans, T)
        result = self._backward_layers(i, bans, T, forward)
        self._layers[key] = result
        return result

    def _forward_states(self, i, bans, T):
        lat = self.lattice
        forward = [{self.starts[i]}]
        for k in range(1, T + 1):
            self.clock()
            forward.append({lat.primitives[pid].end for u in forward[-1]
                            for pid in lat.outgoing[u]
                            if (k, -1, pid) not in bans
                            and self.reverse[i][lat.primitives[pid].end] <= T-k})
        return forward

    def _backward_layers(self, i, bans, T, forward):
        lat = self.lattice
        states = [set() for _ in range(T + 1)]
        edges = [set() for _ in range(T + 1)]
        states[T] = forward[T] & {self.goals[i]}
        for k in range(T, 0, -1):
            self.clock()
            edges[k] = {pid for v in states[k] for pid in lat.incoming[v]
                        if lat.primitives[pid].start in forward[k-1]
                        and (k, -1, pid) not in bans}
            states[k-1] = {lat.primitives[pid].start for pid in edges[k]}
        return (tuple(tuple(sorted(x)) for x in states),
                tuple(tuple(sorted(x)) for x in edges))

    def rejected(self, constraints, T, first):
        self.s['cert_calls'] += 1
        layers = [self.layers(i, b, T)[0] for i, b in enumerate(constraints)]
        order = [first] + [k for k in range(T + 1) if k != first]
        for k in order:
            self.clock()
            positions = [self.lattice.nodes[list(layer[k]), :2] for layer in layers]
            if certificate.rejected(self.basis, positions, self.epsilon, deadline=self.deadline):
                self.s['cert_pruned'] += 1
                return True
        return False

    def split(self, constraints, paths, T, k, conflict):
        agents = tuple(map(int, conflict.agents))
        fallback = [(i, frozenset({(k, -1, paths[i][k-1])})) for i in agents]
        agents = conflict.split_agents(self.point_dual) if self.grouped else ()
        if not agents:
            return fallback
        lat = self.lattice
        ids, scores, current = [], [], []
        origin = lat.primitives[paths[agents[0]][k-1]].pose(conflict.time)[:2]
        for i in agents:
            self.clock()
            choices = np.asarray(self.layers(i, constraints[i], T)[1][k], dtype=int)
            if not len(choices):
                return fallback
            points = np.asarray([lat.primitives[j].pose(conflict.time)[:2] for j in choices])
            vals = conflict.scores(i, points - origin)
            here = np.flatnonzero(choices == paths[i][k-1])
            if not len(here):
                return fallback
            ids.append(choices)
            scores.append(vals)
            current.append(float(vals[here[0]]))
        threshold = self.epsilon + 1e-9
        if sum(current) <= threshold:
            return fallback
        result = _make_bans(agents, ids, scores, current, threshold, k, 'skip', self.clock)
        if any((k, -1, paths[i][k-1]) not in bans for i, bans in result):
            return fallback
        self.s['certificate_splits'] += 1
        grouped = any(len(b) > 1 for _, b in result)
        if conflict.dual is not None:
            self.s['point_dual_splits'] += 1
            self.s['point_dual_enlarged_splits'] += int(grouped)
        self.s['grouped_splits'] += int(grouped)
        dt = lat.primitives[paths[agents[0]][k-1]].dt
        if grouped and 1e-10 < conflict.time < dt - 1e-10:
            self.s['grouped_interior_splits'] += 1
        self.s['banned_primitives'] += sum(len(b) for _, b in result)
        return result

    def horizon(self, T):
        self._paths, self._layers, self._checks = {}, {}, {}
        root = (frozenset(),) * len(self.starts)
        routes = tuple(self.plan(i, root[i], T) for i in range(len(root)))
        if any(r is None for r in routes):
            return None
        seq = count()
        queue = [(0, next(seq), root, routes)]
        seen = {root}
        self.s['ct_generated'] += 1
        unresolved = False
        while queue:
            self.clock()
            depth, _, constraints, paths = heappop(queue)
            self.s['ct_popped'] += 1
            conflict = None
            try:
                if T == 0:
                    motions = [self.lattice.primitives[self.lattice.wait[u]] for u in self.starts]
                    conflict = self.checker.check(motions)
                    if conflict is not None:
                        return None
                else:
                    for k in range(1, T + 1):
                        self.clock()
                        ids = tuple(p[k-1] for p in paths)
                        if ids in self._checks:
                            self.s['checker_cache_hits'] += 1
                            conflict = self._checks[ids]
                        else:
                            motions = [self.lattice.primitives[pid] for pid in ids]
                            self.s['checker_calls'] += 1
                            conflict = self.checker.check(motions)
                            self._checks[ids] = conflict
                        if conflict is not None:
                            break
            except NumericalAmbiguity:
                # Other nodes at this horizon can still establish feasibility.
                unresolved = True
                self.s['ct_numerically_unresolved'] += 1
                continue
            if conflict is None:
                return [list(p) for p in paths]
            dt = self.lattice.primitives[paths[0][k-1]].dt
            interior = 1e-10 < conflict.time < dt - 1e-10
            self.s[f'{conflict.kind}_conflicts'] += 1
            self.s[f'{conflict.kind}_{"interior" if interior else "endpoint"}_conflicts'] += 1
            if self.rejected(constraints, T, k):
                continue
            self.s['ct_expanded'] += 1
            for i, bans in self.split(constraints, paths, T, k, conflict):
                added = constraints[i] | bans
                child = constraints[:i] + (added,) + constraints[i+1:]
                if child in seen:
                    continue
                seen.add(child)
                self.s['replan_requests'] += 1
                route = self.plan(i, added, T)
                if route is not None:
                    new_paths = paths[:i] + (route,) + paths[i+1:]
                    heappush(queue, (depth + 1, next(seq), child, new_paths))
                    self.s['ct_generated'] += 1
        if unresolved:
            raise NumericalAmbiguity('unresolved constraint-tree node')
        return None

    def solve(self, max_T=None):
        if len(self.starts) != len(self.goals) or len(self.starts) != len(self.template):
            raise ValueError('template, starts and goals must have equal lengths')
        lb = max((d[u] for d, u in zip(self.reverse, self.starts)), default=0)
        if lb > len(self.lattice.nodes):
            return 'unreachable_single', None, None
        # A shortest joint-state path never needs to repeat a joint state.
        limit = prod([len(self.lattice.nodes)] * len(self.starts)) - 1
        if max_T is not None:
            limit = min(limit, int(max_T))
        try:
            for T in range(lb, limit + 1):
                self.clock()
                self.s['horizons'] += 1
                paths = self.horizon(T)
                self.clock()
                if paths is not None:
                    return 'success', paths, T
        except TimeoutError:
            return 'timeout', None, None
        except NumericalAmbiguity:
            return 'numerically_unresolved', None, None
        return 'infeasible', None, None
