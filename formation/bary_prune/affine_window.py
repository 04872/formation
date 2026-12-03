"""Cross-time affine relaxation with independently checked path certificates."""
from time import perf_counter

import clarabel
import numpy as np
from scipy import sparse

from .cbs import CBS


class WindowCBS(CBS):
    """CBS with a fractional, per-agent time-expanded flow relaxation.

    Solver status alone never prunes: a projected dual is checked against exact
    shortest path dynamic programs on the reachable graphs of the agents.
    """

    def __init__(self, case, enabled, deadline, *, window_size=3):
        super().__init__(case, enabled, deadline)
        if window_size < 1:
            raise ValueError('window_size must be positive')
        self.window_size = int(window_size)
        self._affine_conflict = False
        self.propagate = False
        self.window_bans = {}
        self._conflict_paths = None
        self.design = self.fit.design
        self.projector = self.fit.residual
        # For any integral feasible pose X beta, every row has length <= M+eps.
        # The minimum-norm beta is therefore bounded even when the numerical
        # dual does not annihilate the template coordinates exactly.
        position_bound = max(np.linalg.norm(p, axis=1).max() for p in self.case.points)
        self.beta_bound = (np.linalg.norm(np.linalg.pinv(self.design), ord=2)
                           * np.sqrt(self.case.n) * (position_bound + self.fit.epsilon))

    def conflict(self, paths):
        self._conflict_paths = paths
        result = super().conflict(paths)
        self._affine_conflict = result is not None and all(ban[1] == -1 for _, ban in result[1])
        return result

    def _graphs(self, constraints, T, times):
        result = []
        for i, bans in enumerate(constraints):
            layers = self.id_layers(i, bans, T)
            vertices = [layers[k] for k in times]
            edges = []
            for j in range(len(times)-1):
                target = set(vertices[j+1])
                edges.append([(u, v) for u in vertices[j] for v in self.graph[i][u]
                              if v in target and (times[j+1], -1, v) not in bans
                              and (times[j+1], u, v) not in bans])
            result.append((vertices, edges))
        return result

    def _dual(self, graphs, times):
        n, m = self.case.n, len(times)
        # Variable allocation: node marginals, edge flows, affine parameters,
        # residual vectors, and the common upper error t.
        cursor = 0
        nodes, arcs = [], []
        for vertices, edges in graphs:
            ni, ei = [], []
            for vs in vertices:
                ni.append({v: cursor+j for j, v in enumerate(vs)})
                cursor += len(vs)
            for es in edges:
                ei.append({edge: cursor+j for j, edge in enumerate(es)})
                cursor += len(es)
            nodes.append(ni)
            arcs.append(ei)
        na = cursor
        cursor += m * 6
        nr = cursor
        cursor += m * n * 2
        t = cursor
        size = t + 1
        rows, cols, vals, rhs = [], [], [], []
        def row(entries, b=0.):
            r = len(rhs)
            for col, val in entries:
                if val:
                    rows.append(r); cols.append(col); vals.append(val)
            rhs.append(b)
        for i, (vertices, edges) in enumerate(graphs):
            row([(nodes[i][0][v], 1.) for v in vertices[0]], 1.)
            for j, es in enumerate(edges):
                for u in vertices[j]:
                    row([(nodes[i][j][u], -1.)] +
                        [(arcs[i][j][u, v], 1.) for a, v in es if a == u])
                for v in vertices[j+1]:
                    row([(nodes[i][j+1][v], -1.)] +
                        [(arcs[i][j][u, v], 1.) for u, b in es if b == v])
        design = self.design
        dual_rows = np.empty((m, n, 2), dtype=int)
        for j in range(m):
            for i in range(n):
                for d in range(2):
                    dual_rows[j, i, d] = len(rhs)
                    entries = [(nodes[i][j][v], self.case.points[i][v, d]) for v in graphs[i][0][j]]
                    entries += [(na + j*6 + d*3 + a, -design[i, a]) for a in range(3)]
                    entries += [(nr + (j*n+i)*2+d, -1.)]
                    row(entries)
        eq = len(rhs)
        # All marginals and arcs nonnegative, as conic slacks.
        for col in range(na):
            row([(col, -1.)])
        nonnegative = na
        for j in range(m):
            for i in range(n):
                row([(t, -1.)])
                for d in range(2):
                    row([(nr + (j*n+i)*2+d, -1.)])
        matrix = sparse.csc_matrix((vals, (rows, cols)), shape=(len(rhs), size))
        q = np.zeros(size); q[t] = 1.
        cones = [clarabel.ZeroConeT(eq), clarabel.NonnegativeConeT(nonnegative)]
        cones.extend(clarabel.SecondOrderConeT(3) for _ in range(m*n))
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.time_limit = max(0.001, self.deadline - perf_counter())
        solver = clarabel.DefaultSolver(sparse.csc_matrix((size, size)), q, matrix,
                                        np.asarray(rhs), cones, settings)
        solution = solver.solve()
        if solution.z is None or len(solution.z) < eq:
            return None
        y = np.asarray(solution.z)[dual_rows]
        if not np.isfinite(y).all():
            return None
        # Remove all affine template components, independently at each time.
        return self.projector @ y

    def _verify(self, graphs, y, times):
        magnitude = float(np.max(np.abs(y)))
        if not np.isfinite(magnitude) or magnitude < 1e-14:
            return False
        y = y / magnitude
        scale = max(1., max(float(np.max(np.abs(p))) for p in self.case.points))
        norm = float(np.linalg.norm(y, axis=2).sum())
        threshold = self.fit.epsilon * norm
        defect = self.design.T @ y
        threshold += self.beta_bound * np.linalg.norm(defect, axis=(1, 2)).sum()
        margin = 1e-8 * scale * max(1., y.shape[0] * y.shape[1], norm)
        for sign in (1., -1.):
            forwards, backwards, minima = [], [], []
            for i, (vertices, edges) in enumerate(graphs):
                costs = [{v: sign * float(y[j, i] @ self.case.points[i][v])
                          for v in vs} for j, vs in enumerate(vertices)]
                f = [costs[0]]
                for j, es in enumerate(edges):
                    nxt = {v: float('inf') for v in vertices[j+1]}
                    for u, v in es:
                        nxt[v] = min(nxt[v], f[j][u] + costs[j+1][v])
                    f.append(nxt)
                if not f[-1]:
                    return False
                minima.append(min(f[-1].values()))
                forwards.append(f)
                if self.propagate:
                    back = [None] * len(vertices)
                    back[-1] = {v: 0. for v in vertices[-1]}
                    for j in range(len(edges)-1, -1, -1):
                        back[j] = {u: float('inf') for u in vertices[j]}
                        for u, v in edges[j]:
                            back[j][u] = min(back[j][u], costs[j+1][v] + back[j+1][v])
                    backwards.append(back)
            total = sum(minima)
            if total > threshold + margin:
                gap = total - threshold
                if not self.s['window_witness_count']:
                    self.s['window_bound_first'] = total
                    self.s['window_threshold_first'] = threshold
                    self.s['window_gap_first'] = gap
                self.s['window_witness_count'] += 1
                self.s['window_gap_max'] = max(self.s['window_gap_max'], gap)
                return True
            if self.propagate:
                for i, (vertices, _) in enumerate(graphs):
                    for j, vs in enumerate(vertices):
                        for v in vs:
                            lower = total - minima[i] + forwards[i][j][v] + backwards[i][j][v]
                            if lower > threshold + margin:
                                self.window_bans.setdefault(i, set()).add((times[j], -1, v))
        return False

    def rejected(self, constraints, T, k):
        self.window_bans = {}
        if self.enabled and super().rejected(constraints, T, k):
            return True
        if not self._affine_conflict or T <= 1:
            return False
        start = max(1, min(k - self.window_size // 2, T - min(self.window_size, T-1)))
        times = tuple(range(start, min(T, start + self.window_size)))
        self.s['window_calls'] += 1
        t0 = perf_counter()
        try:
            graphs = self._graphs(constraints, T, times)
            if any(not vs for vertices, _ in graphs for vs in vertices):
                return False
            self.clock()
            try:
                y = self._dual(graphs, times)
            except (ValueError, RuntimeError, ArithmeticError):
                self.s['window_solver_errors'] += 1
                return False
            self.clock()
            if y is not None and self._verify(graphs, y, times):
                self.s['window_prunes'] += 1
                self.s['window_root_prunes'] += int(all(not b for b in constraints))
                return True
            if self.propagate and self._conflict_paths is not None:
                poses = np.array([[self.case.points[i][self._conflict_paths[i][h]]
                                   for i in range(self.case.n)] for h in times])
                fallback = self.projector @ poses
                if self._verify(graphs, fallback, times):
                    self.s['window_prunes'] += 1
                    self.s['window_root_prunes'] += int(all(not b for b in constraints))
                    return True
            self.window_bans = {i: frozenset(b) for i, b in self.window_bans.items()}
            self.s['window_unsupported'] += sum(map(len, self.window_bans.values()))
            return False
        finally:
            self.s['window_seconds'] += perf_counter() - t0
