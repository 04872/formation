"""Makespan-ordered EBC/MC with geometric conflict sets on a motion lattice."""
from collections import Counter
from heapq import heappop, heappush
from itertools import combinations, count
from math import hypot, prod
from time import perf_counter

import numpy as np

from . import certificate
from .curve_cbs import CurveCBS
from .curve_conflict import Conflict, CurveChecker
from .ebc_low import ebc_search, reverse_distances
from .group_split import _make_bans
from .search import NumericalAmbiguity


class EBCCBS(CurveCBS):
    def __init__(self, lattice, template, starts, goals, epsilon, radius, deadline, *,
                 polyline=True, three=False, grouped=False, affine_mc=False, mapf=False,
                 point_dual=True):
        self.lattice = lattice
        self.starts, self.goals = tuple(starts), tuple(goals)
        self.epsilon, self.radius, self.deadline = epsilon, radius, deadline
        self.polyline, self.three, self.grouped = polyline, three, grouped
        self.affine_mc, self.mapf = affine_mc, mapf
        self.point_dual = point_dual
        self.s = Counter()
        self.reverse = [reverse_distances(lattice, g) for g in goals]
        self.checker = None if mapf else CurveChecker(template, epsilon, radius,
                                                     point_dual=grouped and point_dual)
        self.basis = certificate.prepare(template) if three else None
        self.xy, self.xy_id = np.unique(lattice.nodes[:, :2], axis=0, return_inverse=True)
        self._reach, self._decisions, self._positions = {}, {}, {}
        self._checks, self._pairs, self._soft_affine = {}, {}, {}
        self.pairs = tuple(combinations(range(len(starts)), 2))

    def layers(self, i, bans, bound):
        key = (i, bans, bound)
        if key not in self._reach:
            forward = self._forward_states(i, bans, bound)
            self._reach[key] = self._backward_layers(i, bans, bound, forward)
        return self._reach[key]

    def _reject(self, constraints, bound, step):
        start = perf_counter()
        self.s['cert_calls'] += 1
        try:
            rows = [self.layers(i, b, bound)[0] for i, b in enumerate(constraints)]
            for t in [step] + [k for k in range(bound + 1) if k != step]:
                self.clock()
                parts = []
                for row in rows:
                    states = row[t]
                    if states not in self._positions:
                        self._positions[states] = tuple(sorted(set(self.xy_id[list(states)])))
                    parts.append(self._positions[states])
                key = (t, tuple(parts))
                if key not in self._decisions:
                    self._decisions[key] = certificate.rejected(
                        self.basis, [self.xy[list(p)] for p in parts], self.epsilon + 1e-9,
                        deadline=self.deadline)
                    self.clock()
                    self.s['cert_geometry_calls'] += 1
                else:
                    self.s['cert_cache_hits'] += 1
                if self._decisions[key]:
                    self.s['cert_raised'] += 1
                    return True
            return False
        finally:
            self.s['cert_s'] += perf_counter() - start

    def _contact(self, a, b):
        key = (min(a, b), max(a, b))
        if key not in self._pairs:
            p, q = (self.lattice.primitives[j] for j in key)
            if self.mapf:
                hit = p.end == q.end or (p.start == q.end and p.end == q.start)
            else:
                hit = self._disk_contact(p, q)
            self._pairs[key] = hit
        return self._pairs[key]

    def _disk_contact(self, p, q):
        """Only a witnessed overlap may enlarge a pair of hard constraint sets."""
        limit = 2 * self.radius - 1e-10
        if hypot(p.x-q.x, p.y-q.y) > limit + (abs(p.v)+abs(q.v))*p.dt:
            return False
        accel = abs(p.w*p.v) + abs(q.w*q.v)
        def delta(t):
            return p.pose(t)[:2] - q.pose(t)[:2]
        pending = [(0., p.dt, delta(0.), delta(p.dt))]
        while pending:
            self.clock()
            l, r, a, b = pending.pop()
            diff = b-a
            u = float(np.clip(-a@diff/(diff@diff), 0, 1)) if diff@diff else 0.
            chord = np.linalg.norm(a + u*diff)
            error = accel * (r-l)**2 / 8
            if chord - error >= limit:
                continue
            if chord + error < limit or min(np.linalg.norm(a), np.linalg.norm(b)) < limit:
                return True
            mid = (l+r)/2
            if r-l <= 1e-9:
                continue
            m = delta(mid)
            pending.extend(((l, mid, a, m), (mid, r, m, b)))
        return False

    def _check(self, ids):
        if ids not in self._checks:
            if self.mapf:
                conflict = next((Conflict('collision', 1., (i, j)) for i, j in self.pairs
                                 if self._contact(ids[i], ids[j])), None)
            else:
                conflict = self.checker.check([self.lattice.primitives[x] for x in ids])
            self._checks[ids] = conflict
        return self._checks[ids]

    def _pad(self, paths, bound):
        return tuple(p + (self.lattice.wait[g],)*(bound-len(p)) for p, g in zip(paths, self.goals))

    def _replan(self, i, bans, bound, paths):
        others = self._pad(paths, bound)
        def penalty(t, action):
            ids = tuple(action if j == i else r[t-1] for j, r in enumerate(others))
            cost = sum(self._contact(action, b) for j, b in enumerate(ids) if i != j)
            if self.affine_mc:
                if ids not in self._soft_affine:
                    motions = [self.lattice.primitives[j] for j in ids]
                    try:
                        bad = self.checker.check(motions, include_pairs=False) is not None
                    except NumericalAmbiguity:
                        # Ranking only. The independent hard check still certifies every solution.
                        bad = True
                    self._soft_affine[ids] = bad
                cost += self._soft_affine[ids]
            return cost
        self.s['replans'] += 1
        route, stats = ebc_search(self.lattice, self.starts[i], self.goals[i], bans, bound,
                                  penalty, self.deadline, self.reverse[i])
        self.s.update(stats)
        return route

    def _pair_split(self, constraints, paths, bound, step, agents):
        lat = self.lattice
        ids = [paths[i][step-1] for i in agents]
        if self.mapf:
            a, b = [lat.primitives[j] for j in ids]
            return [(i, frozenset((step, -1, p) for p in
                        (lat.incoming[a.end] if a.end == b.end else (pid,))))
                    for i, pid in zip(agents, ids)]
        # MC-CBS-style disjunctive action sets. Every cross-pair must collide.
        sides = [[ids[0]], [ids[1]]]
        for side, agent in enumerate(agents):
            for pid in self.layers(agent, constraints[agent], bound)[1][step]:
                if pid != ids[side] and all(self._contact(pid, opp) for opp in sides[1-side]):
                    sides[side].append(pid)
        self.s['body_set_splits'] += 1
        self.s['body_enlarged_splits'] += int(any(len(s)>1 for s in sides))
        return [(i, frozenset((step, -1, p) for p in side)) for i, side in zip(agents, sides)]

    def _affine_split(self, constraints, paths, bound, step, conflict):
        lat = self.lattice
        agents = conflict.agents
        actions = [paths[i][step-1] for i in agents]
        # Synchronous lines are affine-feasible throughout if both endpoints fit.
        vertex = self.polyline and (conflict.time == 0. or conflict.time == lat.primitives[actions[0]].dt)
        k = step - int(vertex and conflict.time == 0.)
        if vertex:
            keys = [lat.primitives[p].end if k == step else lat.primitives[p].start for p in actions]
        else:
            keys = actions
        bans = [(i, frozenset({(k, -1, key)})) for i, key in zip(agents, keys)]
        split_agents = conflict.split_agents(self.point_dual) if self.grouped else ()
        if split_agents:
            choices, scores, current = [], [], []
            origin = lat.primitives[actions[0]].pose(conflict.time)[:2]
            for i, key in zip(agents, keys):
                if i not in split_agents:
                    continue
                ids = np.array(self.layers(i, constraints[i], bound)[0 if vertex else 1][k], dtype=int)
                xy = lat.nodes[ids, :2] if vertex else np.array(
                    [lat.primitives[j].pose(conflict.time)[:2] for j in ids])
                vals = conflict.scores(i, xy-origin)
                choices.append(ids)
                scores.append(vals)
                current.append(vals[np.flatnonzero(ids == key)[0]])
            threshold = self.epsilon + 1e-9
            if sum(current) > threshold:
                bans = _make_bans(split_agents, choices, scores, current, threshold, k,
                                  'original', self.clock)
                enlarged = int(any(len(s)>1 for _, s in bans))
                self.s['affine_enlarged_splits'] += enlarged
                if conflict.dual is not None:
                    self.s['point_dual_splits'] += 1
                    self.s['point_dual_enlarged_splits'] += enlarged
        if vertex:
            # Ban all ways of reaching the vertex, also at future, larger CT bounds.
            return [(i, frozenset((k, -1, p) for _, _, v in side for p in lat.incoming[v]))
                    for i, side in bans]
        return bans

    def solve(self, max_T=None):
        try:
            return self._search(max_T)
        except TimeoutError:
            return 'timeout', None, None
        except NumericalAmbiguity:
            return 'numerically_unresolved', None, None

    def _search(self, max_T):
        lat = self.lattice
        empty = (frozenset(),)*len(self.starts)
        roots = []
        for i, (start, goal) in enumerate(zip(self.starts, self.goals)):
            h = self.reverse[i][start]
            if not np.isfinite(h):
                return 'unreachable_single', None, None
            path, stats = ebc_search(lat, start, goal, empty[i], h, lambda t,p: 0,
                                     self.deadline, self.reverse[i])
            self.s.update(stats)
            roots.append(path)
        routes = tuple(roots)
        root_bound = max(map(len, routes))
        self.root_bound = root_bound
        limit = prod([len(lat.nodes)]*len(roots))-1 if max_T is None else max_T
        if any(self._check(tuple(lat.wait[u] for u in states)) for states in (self.starts, self.goals)):
            return 'infeasible', None, None
        seq = count()
        queue = [(root_bound, next(seq), empty, routes, None)]
        seen = {empty}
        self.s['ct_generated'] += 1
        while queue:
            self.clock()
            bound, _, constraints, routes, parent_conflict = heappop(queue)
            if bound > limit:
                break
            self.s['ct_popped'] += 1
            self.s['last_bound'] = bound
            paths = self._pad(routes, bound)
            for step, ids in enumerate(zip(*paths), 1):
                conflict = self._check(ids)
                if conflict is not None:
                    break
            else:
                self.clock()
                actual = max(map(len, routes))
                if actual != bound:
                    raise RuntimeError('certified CT lower bound exceeds feasible makespan')
                return 'success', paths, actual
            if self.three and self._reject(constraints, bound, step):
                heappush(queue, (bound+1, next(seq), constraints, routes, parent_conflict))
                continue
            signature = (conflict.kind, step, conflict.time, conflict.agents)
            self.s['ct_expanded'] += 1
            self.s[conflict.kind+'_splits'] += 1
            if signature == parent_conflict:
                self.s[conflict.kind+'_repeated'] += 1
            branches = (self._pair_split(constraints, paths, bound, step, conflict.agents)
                        if conflict.kind == 'collision' else
                        self._affine_split(constraints, paths, bound, step, conflict))
            for i, bans in branches:
                child = constraints[:i] + (constraints[i] | bans,) + constraints[i+1:]
                if child in seen:
                    continue
                seen.add(child)
                route = self._replan(i, child[i], bound, routes)
                if route is not None:
                    new = routes[:i] + (route,) + routes[i+1:]
                    heappush(queue, (max(bound,len(route)), next(seq), child, new, signature))
                    self.s['ct_generated'] += 1
        return 'infeasible', None, None
