"""CBS with circuit-certified multi-vertex affine conflict splits."""

import numpy as np

from .cbs import CBS


class GroupSplitCBS(CBS):
    """Expand each side of a separating affine conflict over reachable vertices.

    ``grouped=False`` uses the same conflict selection and point splits, for a
    directly comparable baseline. A positive margin protects the strict dual
    inequality against roundoff.
    """

    def __init__(self, case, enabled, deadline, *, grouped=True, margin=1e-9):
        super().__init__(case, enabled, deadline)
        if margin < 0:
            raise ValueError('margin must be nonnegative')
        self.grouped = grouped
        self.margin = margin

    def split_bans(self, constraints, paths, T, k, split):
        fallback = super().split_bans(constraints, paths, T, k, split)
        if not split or any(ban[1] != -1 for _, ban in split):
            return fallback
        self.s['affine_splits'] += 1
        if not self.grouped:
            self.s['banned_vertices'] += len(split)
            return fallback

        xy = np.asarray([self.case.points[i][paths[i][k]] for i in range(self.case.n)])
        origin = xy[0]
        residual = self.fit.circuits @ (xy - origin)
        lengths = np.linalg.norm(residual, axis=1)
        candidates = np.flatnonzero(lengths > self.fit.epsilon + 1e-10)
        if not len(candidates):
            self.s['banned_vertices'] += len(split)
            return fallback
        weights = self.fit.circuits[candidates[0]]
        agents = [i for i, _ in split]
        if set(agents) != set(np.flatnonzero(weights)):
            self.s['banned_vertices'] += len(split)
            return fallback
        direction = residual[candidates[0]] / lengths[candidates[0]]
        threshold = self.fit.epsilon + self.margin
        # Use the same vectorized calculation for both current vertices and
        # candidate vertices, so boundary equality is consistent.
        scores, vertices, minima, lower_scores = [], [], [], []
        for i in agents:
            self.clock()
            ids = np.asarray(self.id_layers(i, constraints[i], T)[k], dtype=int)
            vals = weights[i] * ((self.case.points[i][ids] - origin) @ direction)
            here = np.flatnonzero(ids == paths[i][k])
            if not len(here):
                self.s['banned_vertices'] += len(split)
                return fallback
            value = float(vals[here[0]])
            scores.append(vals)
            vertices.append(ids)
            minima.append(value)
            lower_scores.append(np.unique(vals[vals < value])[::-1])
        minima = np.array(minima)
        if minima.sum() <= threshold:
            self.s['banned_vertices'] += len(split)
            return fallback
        offsets = [0] * len(agents)
        while True:
            changed = False
            for j in range(len(agents)):
                self.clock()
                if offsets[j] == len(lower_scores[j]):
                    continue
                candidate = float(lower_scores[j][offsets[j]])
                if float(minima.sum() - minima[j] + candidate) > threshold:
                    minima[j] = candidate
                    offsets[j] += 1
                    changed = True
            if not changed:
                break
        result = [(i, frozenset((k, -1, int(v)) for v in ids[vals >= floor]))
                  for i, ids, vals, floor in zip(agents, vertices, scores, minima)]
        # A current path must be excluded by each child; retain the original
        # split if a numerical or reachability inconsistency is encountered.
        if any((k, -1, paths[i][k]) not in bans for i, bans in result):
            self.s['banned_vertices'] += len(split)
            return fallback
        self.s['certificate_splits'] += 1
        self.s['grouped_splits'] += int(any(len(bans) > 1 for _, bans in result))
        self.s['banned_vertices'] += sum(len(bans) for _, bans in result)
        return result
