"""Makespan CBS on synchronized roadmaps, with optional affine branch exclusion."""
from collections import Counter
from heapq import heappop, heappush
from itertools import combinations, count
from math import prod
from time import perf_counter

import numpy as np

from . import certificate
from .search import AffineFit, NumericalAmbiguity, distances


class CBS:
    def __init__(self, case, enabled, deadline):
        self.case = case
        self.enabled = enabled
        self.deadline = deadline
        self.fit = AffineFit(case.template, case.epsilon + 1e-9)
        self.s = Counter()
        self.graph = [[tuple(sorted([int(v) for v in edges] + [u]))
                       for u, edges in enumerate(graph)] for graph in case.neighbors]
        self.reverse = [distances(graph, g) for graph, g in zip(case.neighbors, case.goal)]
        self.pairs = np.array(list(combinations(range(case.n), 2))).T
        self.basis = None

    def clock(self):
        if perf_counter() >= self.deadline:
            raise TimeoutError

    def plan(self, i, bans, T):
        """Shortest constrained single path, with legal goal waits through T."""
        key = i, bans
        if key in self.paths:
            return self.paths[key]
        self.s['replans' if bans else 'initial_plans'] += 1
        start, goal = self.case.start[i], self.case.goal[i]
        d = self.reverse[i]
        last_goal_ban = max((k for k, u, v in bans if v == goal and u in (-1, goal)), default=-1)
        pq = [(int(d[start]), 0, start)]
        parent = {(0, start): None}
        path = None
        while pq:
            self.clock()
            _, neg_k, u = heappop(pq)
            k = -neg_k
            if u == goal and k >= last_goal_ban:
                rev = [u]
                state = (k, u)
                while parent[state] is not None:
                    state = parent[state]
                    rev.append(state[1])
                path = tuple(reversed(rev)) + (goal,) * (T-k)
                break
            h = k+1
            if h > T:
                continue
            for v in self.graph[i][u]:
                if (h, v) in parent or h + int(d[v]) > T:
                    continue
                if (h, -1, v) in bans or (h, u, v) in bans:
                    continue
                parent[h, v] = (k, u)
                heappush(pq, (h+int(d[v]), -h, v))
        self.paths[key] = path
        return path

    def conflict(self, paths):
        c = self.case
        xy = np.stack([p[list(nodes)] for p, nodes in zip(c.points, paths)], axis=1)
        ii, jj = self.pairs
        rel = xy[:, ii] - xy[:, jj]
        dr = np.diff(rel, axis=0)
        frac = np.clip(-np.sum(rel[:-1]*dr, axis=2) /
                       np.maximum(np.sum(dr*dr, axis=2), 1e-30), 0., 1.)
        near = rel[:-1] + frac[:, :, None]*dr
        hits = np.argwhere(np.sum(near*near, axis=2) <= (2*c.radius)**2)
        edge_time = int(hits[0, 0])+1 if len(hits) else len(xy)
        valid = self.fit.feasible(xy[:edge_time])
        bad = np.flatnonzero(~valid)
        if len(bad):
            k = int(bad[0])
            # A separating affine dependence proves a four-member conflict.
            # Otherwise the certified infeasible full pose supplies a valid split.
            residual = self.fit.circuits @ (xy[k] - xy[k, 0])
            separating = np.flatnonzero(np.linalg.norm(residual, axis=1) > self.fit.epsilon + 1e-10)
            agents = (np.flatnonzero(self.fit.circuits[separating[0]] != 0)
                      if len(separating) else range(c.n))
            return k, [(int(i), (k, -1, paths[i][k])) for i in agents]
        if len(hits):
            k = edge_time
            return k, [(int(i), (k, paths[i][k-1], paths[i][k])) for i in self.pairs[:, hits[0, 1]]]
        return None

    def id_layers(self, i, bans, T):
        key = i, bans
        if key in self.reach_ids:
            return self.reach_ids[key]
        forward = [{self.case.start[i]}]
        edges = self.graph[i]
        dist = self.reverse[i]
        for k in range(1, T+1):
            self.clock()
            forward.append({v for u in forward[-1] for v in edges[u]
                            if dist[v] <= T-k and (k, -1, v) not in bans and (k, u, v) not in bans})
        # Retain vertices that can finish under future time-indexed constraints.
        suffix = {self.case.goal[i]}
        for k in range(T, 0, -1):
            forward[k] &= suffix
            suffix = {u for v in forward[k] for u in edges[v]
                      if (k, -1, v) not in bans and (k, u, v) not in bans}
        layers = tuple(sorted(vs) for vs in forward)
        self.reach_ids[key] = layers
        return layers

    def layers(self, i, bans, T):
        key = i, bans
        if key not in self.reach:
            self.reach[key] = tuple(self.case.points[i][vs] for vs in self.id_layers(i, bans, T))
        return self.reach[key]

    def rejected(self, constraints, T, k):
        t0 = perf_counter()
        self.s['cert_calls'] += 1
        try:
            if self.basis is None:
                self.basis = certificate.prepare(self.case.template)
            layers = [self.layers(i, b, T) for i, b in enumerate(constraints)]
            order = [k] + [h for h in range(1, T) if h != k]
            for h in order:
                self.clock()
                if certificate.rejected(self.basis, [r[h] for r in layers], self.fit.epsilon,
                                        deadline=self.deadline):
                    self.s['cert_pruned'] += 1
                    return True
            return False
        finally:
            self.s['cert_s'] += perf_counter()-t0

    def split_bans(self, constraints, paths, T, k, split):
        """Return one set of bans per child; default preserves point splitting."""
        return [(i, frozenset((ban,))) for i, ban in split]

    def horizon(self, T):
        self.paths, self.reach, self.reach_ids = {}, {}, {}
        c = self.case
        root = (frozenset(),)*c.n
        routes = tuple(self.plan(i, root[i], T) for i in range(c.n))
        if any(r is None for r in routes):
            return None
        seq = count()
        def priority(paths):
            arrival = [next((k+1 for k in range(T-1, -1, -1) if r[k] != goal), 0)
                       for r, goal in zip(paths, c.goal)]
            return max(arrival), sum(arrival)
        queue = [(priority(routes), next(seq), root, routes)]
        seen = {root}
        self.s['ct_generated'] += 1
        while queue:
            self.clock()
            _, _, constraints, paths = heappop(queue)
            self.s['ct_popped'] += 1
            conflict = self.conflict(paths)
            if conflict is None:
                return list(zip(*paths))
            k, split = conflict
            if self.enabled and self.rejected(constraints, T, k):
                self.s['cert_root'] += int(constraints == root)
                continue
            implied = getattr(self, 'window_bans', None)
            if implied:
                # These certified unary bans hold in EVERY solution of this node.
                # Install them without a complementary child. Paths still valid
                # under the stronger bans remain individually optimal.
                child = tuple(bans | implied.get(i, frozenset()) for i, bans in enumerate(constraints))
                if child != constraints:
                    self.s['forced_nodes'] += 1
                    if child in seen:
                        continue
                    seen.add(child)
                    updated = list(paths)
                    for i, extra in implied.items():
                        if any(paths[i][h] == v for h, _, v in extra):
                            self.s['replan_requests'] += 1
                            self.s['forced_replan_requests'] += 1
                            updated[i] = self.plan(i, child[i], T)
                            if updated[i] is None:
                                break
                    else:
                        updated = tuple(updated)
                        heappush(queue, (priority(updated), next(seq), child, updated))
                        self.s['ct_generated'] += 1
                    continue
            self.s['ct_expanded'] += 1
            branches = self.split_bans(constraints, paths, T, k, split)
            measure_split = getattr(self, 'measure', False) and getattr(self, '_cert_split_measure', False)
            enqueued = 0
            for i, bans in branches:
                added = constraints[i] | bans
                child = constraints[:i] + (added,) + constraints[i+1:]
                if child in seen:
                    continue
                seen.add(child)
                self.s['replan_requests'] += 1
                route = self.plan(i, added, T)
                if route is not None:
                    new_paths = paths[:i] + (route,) + paths[i+1:]
                    heappush(queue, (priority(new_paths), next(seq), child, new_paths))
                    self.s['ct_generated'] += 1
                    enqueued += 1
            if measure_split:
                self.s[f'cert_enqueued_{enqueued}'] += 1
        return None

    def solve(self, offset):
        lb = int(max(d[v] for d, v in zip(self.reverse, self.case.start)))
        if lb >= 1 << 28:
            return 'unreachable_single', None, None
        limit = prod(map(len, self.case.points))-1
        horizons = range(lb, limit+1) if offset is None else (lb+offset,)
        try:
            for T in horizons:
                self.clock()
                self.s['horizons'] += 1
                path = self.horizon(T)
                self.clock()
                if path is not None:
                    return 'success', path, T
        except TimeoutError:
            return 'timeout', None, None
        except NumericalAmbiguity:
            return 'numerically_unresolved', None, None
        return 'infeasible', None, None
