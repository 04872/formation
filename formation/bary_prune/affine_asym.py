"""Four-member asymmetric affine splitting on a synchronous polyline lattice."""
import numpy as np

from .ebc_cbs import EBCCBS
from .search import AffineFit


class AffineAsymCBS(EBCCBS):
    def __init__(self, lattice, template, starts, goals, epsilon, radius, deadline,
                 *, anchor_vertices=False):
        super().__init__(lattice, template, starts, goals, epsilon, radius, deadline,
                         polyline=True, three=False, grouped=False)
        self.anchor_vertices = anchor_vertices
        self.quartets = {}

    def _incompatible(self, agents, fixed, candidates):
        """Exact four-point minimax test, including rank-deficient subtemplates."""
        if agents not in self.quartets:
            design = self.checker.design[list(agents)]
            fit = AffineFit(design[:, 1:], self.epsilon)
            self.quartets[agents] = np.linalg.matrix_rank(design), fit
        rank, fit = self.quartets[agents]
        # Subtract one common origin. The first three positions are fixed.
        anchors = fixed - fixed[0]
        moving = candidates - fixed[0]
        if rank == 3:
            w = fit.circuits[0]
            residual = w[:3] @ anchors + w[3] * moving
            return np.linalg.norm(residual, axis=1) > self.epsilon + self.checker.tol
        self.s['asym_rank_deficient_splits'] += 1
        bad = []
        for point in moving:
            self.clock()
            bad.append(not fit.cone_fit(np.vstack((anchors, point))))
        return np.asarray(bad, dtype=bool)

    def _affine_split(self, constraints, paths, bound, step, conflict):
        agents = conflict.agents
        if len(agents) != 4:
            self.s['asym_nonquartet_splits'] += 1
            return super()._affine_split(constraints, paths, bound, step, conflict)
        lat = self.lattice
        actions = [paths[i][step-1] for i in agents]
        motions = [lat.primitives[p] for p in actions]
        if conflict.time == 0.:
            k, vertices = step-1, [p.start for p in motions]
        elif conflict.time == motions[0].dt:
            k, vertices = step, [p.end for p in motions]
        else:
            raise RuntimeError('a synchronous line affine violation must have an endpoint witness')
        if k == 0:
            raise RuntimeError('infeasible initial formation should have been rejected at the root')

        target = agents[3]
        choices = np.asarray(self.layers(target, constraints[target], bound)[0][k], dtype=int)
        incompatible = choices[self._incompatible(agents, lat.nodes[vertices[:3], :2],
                                                  lat.nodes[choices, :2])]
        if vertices[3] not in incompatible:
            raise RuntimeError('current quartet does not reproduce its reported affine conflict')

        def forbid_positions(ids):
            return frozenset((k, -1, p) for v in ids for p in lat.incoming[v])

        if self.anchor_vertices:
            branches = [(i, forbid_positions([v])) for i, v in zip(agents[:3], vertices[:3])]
        else:
            branches = [(i, frozenset({(step, -1, a)})) for i, a in zip(agents[:3], actions[:3])]
        branches.append((target, forbid_positions(incompatible)))
        self.s['asym_quartet_splits'] += 1
        self.s['asym_candidate_positions'] += len(choices)
        self.s['asym_banned_positions'] += len(incompatible)
        self.s['affine_enlarged_splits'] += int(len(incompatible) > 1)
        return branches
