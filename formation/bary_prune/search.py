"""Time-bounded joint graph search with optional branch-level barycentric exclusion."""
from collections import deque
from itertools import combinations, islice, product
from math import prod
from time import perf_counter

import clarabel
import numpy as np
from scipy.sparse import csc_matrix

from . import certificate


class NumericalAmbiguity(Exception):
    """Neither a feasible affine fit nor a separating dual bound was obtained."""


class AffineFit:
    """Feasibility of the product of Euclidean error disks around an affine image."""

    def __init__(self, template, epsilon):
        self.design = np.column_stack((np.ones(len(template)), template))
        self.residual = np.eye(len(template)) - self.design @ np.linalg.pinv(self.design)
        self.epsilon = epsilon
        circuits = []
        # Any four rows have an affine dependence. Each dependence is a valid dual bound.
        for ids in islice(combinations(range(len(template)), 4), 35):
            _, _, vt = np.linalg.svd(self.design[list(ids)].T, full_matrices=True)
            weights = vt[-1]
            circuit = np.zeros(len(template))
            circuit[list(ids)] = weights / np.sum(abs(weights))
            circuits.append(circuit)
        self.circuits = np.array(circuits)
        self.solver = None

    def cone_fit(self, points):
        # min t subject to (t, p_i - M_i beta) in the 3-D Lorentz cone.
        n = len(points)
        rhs = np.zeros((n,3))
        rhs[:,1:] = points
        if self.solver is None:
            matrix = np.zeros((n,3,7))
            matrix[:,0,-1] = -1.
            matrix[:,1,:3] = self.design
            matrix[:,2,3:6] = self.design
            settings = clarabel.DefaultSettings()
            settings.verbose = False
            settings.tol_gap_abs = settings.tol_feas = settings.tol_gap_rel = 1e-10
            self.solver = clarabel.DefaultSolver(
                csc_matrix((7,7)), np.eye(7)[-1], csc_matrix(matrix.reshape(-1,7)),
                rhs.ravel(), [clarabel.SecondOrderConeT(3) for _ in range(n)], settings)
        else:
            self.solver.update(b=rhs.ravel())
        solution = self.solver.solve()
        beta = np.asarray(solution.x[:6]).reshape(2,3).T
        upper = np.linalg.norm(points - self.design @ beta, axis=1).max()
        if upper <= self.epsilon:
            return True
        # Project onto affine annihilator. Divide by sum of Euclidean row norms.
        dual = self.residual @ np.array(solution.z).reshape(n,3)[:,1:]
        norm = np.linalg.norm(dual,axis=1).sum()
        if norm and abs(np.sum(dual * points))/norm > self.epsilon + 1.e-10:
            return False
        raise NumericalAmbiguity

    def feasible(self, points):
        # Subtract a common position to limit cancellation in residual calculations.
        points = points - points[:, :1, :]
        if len(self.design) == 3:
            return np.ones(len(points), bool)
        if len(self.design) == 4:
            # One affine dependence. Its vector discrepancy can be distributed
            # among the four error disks exactly in proportion to |lambda_i|.
            return np.linalg.norm(self.circuits[0] @ points,axis=1) <= self.epsilon
        residual = self.residual @ points
        err2 = np.sum(residual**2,axis=2)
        ok = err2.max(axis=1) <= self.epsilon**2
        uncertain = ~ok & (err2.mean(axis=1) <= (self.epsilon+1.e-10)**2)
        ids = np.flatnonzero(uncertain)
        if len(ids):
            discrepancy = self.circuits @ points[ids]
            possible = (discrepancy**2).sum(axis=2).max(axis=1) <= (self.epsilon+1.e-10)**2
            for index in ids[possible]:
                ok[index] = self.cone_fit(points[index])
        return ok


def distances(adjacency, source):
    """Hop counts on an undirected, obstacle-certified single-agent roadmap."""
    dist = np.full(len(adjacency), 1 << 28, dtype=np.int32)
    dist[source] = 0
    queue = deque([source])
    while queue:
        u = queue.popleft()
        for v in adjacency[u]:
            if dist[v] > dist[u]+1:
                dist[v] = dist[u]+1
                queue.append(v)
    return dist


def solve(case, epsilon, enabled, deadline, stats=None, *, branch_stride=3, fixed_T=None, max_extra=None):
    """Try inclusive horizons in order. fixed_T accepts an absolute integer horizon.

    For the additional fixed-budget diagnostics, ('lb_plus', d) requests LB+d
    after computing the same single-agent distances inside the timed run.
    """
    stats = {} if stats is None else stats
    stats.update(expanded=0, generated=0, certificate_calls=0, certificate_layers=0,
                 certificate_seconds=0., certificate_prunes=0, root_certificate_prunes=0,
                 single_prunes=0, single_dead_actions=0, fit_checks=0)
    horizons = []
    n = len(case.start)
    start, goal = tuple(case.start), tuple(case.goal)
    points = case.points
    # All unit-cost edges have already been certified against static obstacles at build time.
    graph = case.neighbors
    lower = None

    def result(status, path=None):
        return dict(status=status, lower_bound=lower, makespan=None if path is None else len(path)-1,
                    path=path, horizons=horizons, stats=stats.copy())

    def check_time():
        if deadline is not None and perf_counter() >= deadline:
            raise TimeoutError

    fit = AffineFit(case.template, epsilon + 1.e-9)
    positions = lambda state: np.stack([points[i][v] for i,v in enumerate(state)])
    pairs = np.array(list(combinations(range(n),2))).T
    ii,jj = pairs
    def valid_pose(state):
        p = positions(state)
        return bool(fit.feasible(p[None])[0] and
                    np.all(((p[ii]-p[jj])**2).sum(axis=1) > (2*case.radius)**2))
    if not valid_pose(start) or not valid_pose(goal):
        return result('invalid_endpoints')
    reverse = [distances(graph[i], goal[i]) for i in range(n)]
    lower = int(max(reverse[i][v] for i,v in enumerate(start)))
    if lower >= (1 << 28):
        stats['single_prunes'] += 1
        lower = None
        return result('no_single_robot_path')
    if isinstance(fixed_T,(tuple,list)):
        fixed_T = lower + fixed_T[1]
    simple_path_bound = prod(len(row) for row in points)-1
    last = simple_path_bound if max_extra is None else min(simple_path_bound,lower+max_extra)
    bounds = [fixed_T] if fixed_T is not None else range(lower,last+1)
    cached = [{} for _ in range(n)]
    basis = None
    def reject(state, left):
        nonlocal basis
        stats['certificate_calls'] += 1
        t0 = perf_counter()
        try:
            if basis is None:
                basis = certificate.prepare(case.template)
            forward = []
            for i,v in enumerate(state):
                if v not in cached[i]:
                    cached[i][v] = distances(graph[i],v)
                forward.append(cached[i][v])
            for step in range(1,left):
                check_time()
                sets = [points[i][(forward[i]<=step) & (reverse[i]<=left-step)] for i in range(n)]
                # Every current agent has a time-feasible single path, with implicit waits.
                stats['certificate_layers'] += 1
                if certificate.rejected(basis,sets,fit.epsilon,deadline=deadline):
                    stats['certificate_prunes'] += 1
                    return True
            return False
        finally:
            stats['certificate_seconds'] += perf_counter()-t0

    try:
        for T in bounds:
            check_time()
            before = stats.copy()
            entry = dict(T=int(T),status='running')
            horizons.append(entry)
            dead = set()
            route = [start]
            def visit(state, k):
                check_time()
                left = T-k
                if state == goal:
                    return True
                key = (k,state)
                if key in dead:
                    return False
                dead.add(key)
                if any(reverse[i][v]>left for i,v in enumerate(state)):
                    stats['single_prunes'] += 1
                    return False
                if (enabled and n>3 and left>=2 and
                    (k == 0 or (branch_stride>0 and k%branch_stride==0)) and reject(state,left)):
                    stats['root_certificate_prunes'] += int(k==0)
                    return False
                stats['expanded'] += 1
                options=[]
                for i,u in enumerate(state):
                    reachable = sorted((int(v) for v in (*graph[i][u],u) if reverse[i][v]<=left-1),
                                       key=lambda v:(reverse[i][v],v))
                    stats['single_dead_actions'] += len(graph[i][u])+1-len(reachable)
                    options.append(reachable)
                transitions = product(*options)
                p0 = positions(state)
                sep0 = p0[ii]-p0[jj]
                while True:
                    check_time()
                    chunk = list(islice(transitions,128))
                    if not chunk:
                        return False
                    stats['generated'] += len(chunk)
                    ids = np.array(chunk)
                    p1 = np.stack([points[i][ids[:,i]] for i in range(n)],axis=1)
                    delta = p1[:,ii] - p1[:,jj] - sep0
                    denom = np.sum(delta*delta,axis=2)
                    u = np.clip(-np.sum(delta*sep0,axis=2)/np.maximum(denom,1.e-30),0.,1.)
                    diff = sep0 + u[:,:,None]*delta
                    candidates = np.flatnonzero(np.all((diff**2).sum(axis=2)>(2*case.radius)**2,axis=1))
                    stats['fit_checks'] += len(candidates)
                    if not len(candidates):
                        continue
                    for idx in candidates[fit.feasible(p1[candidates])]:
                        successor=chunk[idx]
                        route.append(successor)
                        if visit(successor,k+1):
                            return True
                        route.pop()
            found = visit(start,0)
            entry.update(status='success' if found else 'infeasible',
                         expanded=stats['expanded']-before['expanded'],
                         extra_prunes=stats['certificate_prunes']-before['certificate_prunes'])
            check_time()
            if found:
                return result('success',route.copy())
    except (TimeoutError,NumericalAmbiguity) as exc:
        status = 'timeout' if isinstance(exc,TimeoutError) else 'numerically_unresolved'
        if horizons:
            horizons[-1]['status'] = status
        return result(status)
    if fixed_T is not None:
        return result('infeasible_at_T')
    return result('infeasible' if last == simple_path_bound else 'no_path_within_cap')
