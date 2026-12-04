"""CBS with circuit-certified multi-vertex affine conflict splits."""

import numpy as np

from .cbs import CBS


def _make_bans(agents, vertices, scores, current, threshold, k, policy, clock,
               original=None, lower_scores=None):
    """Construct a certified product exclusion from a separating circuit."""
    minima = np.array(current, dtype=float)
    excluded = set()
    if policy == 'adaptive':
        if original is None:
            original = _make_bans(agents, vertices, scores, current, threshold,
                                  k, 'original', clock, lower_scores=lower_scores)
        original_live = [entry for entry, ids in zip(original, vertices)
                         if len(entry[1]) < len(ids)]
        layer_minima = [float(vals.min()) for vals in scores]
        gaps = [float(value - floor) for value, floor in zip(minima, layer_minima)]
        for j in sorted(range(len(agents)), key=lambda j: gaps[j]):
            if float(minima.sum() - minima[j] + layer_minima[j]) > threshold:
                minima[j] = layer_minima[j]
                excluded.add(j)
            else:
                break
        if len(agents) - len(excluded) >= len(original_live):
            return original_live
    if lower_scores is None:
        lower_scores = [np.unique(vals[vals < value])[::-1]
                        for vals, value in zip(scores, current)]
    offsets = [0] * len(agents)
    while True:
        changed = False
        for j in range(len(agents)):
            clock()
            if j in excluded or offsets[j] == len(lower_scores[j]):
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
    if policy == 'adaptive':
        result = [entry for j, entry in enumerate(result) if j not in excluded]
    elif policy == 'skip':
        result = [entry for entry, ids in zip(result, vertices) if len(entry[1]) < len(ids)]
    return result


class GroupSplitCBS(CBS):
    """Expand each side of a separating affine conflict over reachable vertices.

    ``grouped=False`` uses the same conflict selection and point splits, for a
    directly comparable baseline. A positive margin protects the strict dual
    inequality against roundoff.
    """

    def __init__(self, case, enabled, deadline, *, grouped=True, margin=1e-9,
                 policy='original', measure=False, split_observer=None):
        super().__init__(case, enabled, deadline)
        if margin < 0:
            raise ValueError('margin must be nonnegative')
        if policy not in ('original', 'skip', 'adaptive'):
            raise ValueError('unknown group split policy')
        self.grouped = grouped
        self.margin = margin
        self.policy = policy
        self.measure = measure
        self.split_observer = split_observer

    def split_bans(self, constraints, paths, T, k, split):
        self._cert_split_measure = False
        fallback = super().split_bans(constraints, paths, T, k, split)
        if not split or any(ban[1] != -1 for _, ban in split):
            if self.measure:
                self.s['split_collision_fallback'] += 1
            return fallback
        self.s['affine_splits'] += 1
        if not self.grouped:
            if self.measure:
                self.s['split_ungrouped_fallback'] += 1
            self.s['banned_vertices'] += len(split)
            return fallback

        xy = np.asarray([self.case.points[i][paths[i][k]] for i in range(self.case.n)])
        origin = xy[0]
        residual = self.fit.circuits @ (xy - origin)
        lengths = np.linalg.norm(residual, axis=1)
        candidates = np.flatnonzero(lengths > self.fit.epsilon + 1e-10)
        if not len(candidates):
            if self.measure:
                self.s['split_no_certificate_fallback'] += 1
            self.s['banned_vertices'] += len(split)
            return fallback
        weights = self.fit.circuits[candidates[0]]
        agents = [i for i, _ in split]
        if set(agents) != set(np.flatnonzero(weights)):
            if self.measure:
                self.s['split_other_fallback'] += 1
            self.s['banned_vertices'] += len(split)
            return fallback
        direction = residual[candidates[0]] / lengths[candidates[0]]
        threshold = self.fit.epsilon + self.margin
        # Use the same vectorized calculation for both current vertices and
        # candidate vertices, so boundary equality is consistent.
        scores, vertices, minima = [], [], []
        for i in agents:
            self.clock()
            ids = np.asarray(self.id_layers(i, constraints[i], T)[k], dtype=int)
            vals = weights[i] * ((self.case.points[i][ids] - origin) @ direction)
            here = np.flatnonzero(ids == paths[i][k])
            if not len(here):
                if self.measure:
                    self.s['split_other_fallback'] += 1
                self.s['banned_vertices'] += len(split)
                return fallback
            value = float(vals[here[0]])
            scores.append(vals)
            vertices.append(ids)
            minima.append(value)
        minima = np.array(minima)
        if minima.sum() <= threshold:
            if self.measure:
                self.s['split_other_fallback'] += 1
            self.s['banned_vertices'] += len(split)
            return fallback
        original = None
        lower_scores = None
        if self.policy == 'adaptive':
            lower_scores = [np.unique(vals[vals < value])[::-1]
                            for vals, value in zip(scores, minima)]
            original = _make_bans(agents, vertices, scores, minima, threshold,
                                  k, 'original', self.clock, lower_scores=lower_scores)
        result = _make_bans(agents, vertices, scores, minima, threshold, k,
                            self.policy, self.clock, original, lower_scores)
        # A current path must be excluded by each child; retain the original
        # split if a numerical or reachability inconsistency is encountered.
        if any((k, -1, paths[i][k]) not in bans for i, bans in result):
            if self.measure:
                self.s['split_other_fallback'] += 1
            self.s['banned_vertices'] += len(split)
            return fallback
        self.s['certificate_splits'] += 1
        self.s['grouped_splits'] += int(any(len(bans) > 1 for _, bans in result))
        self.s['banned_vertices'] += sum(len(bans) for _, bans in result)
        if self.measure:
            self._cert_split_measure = True
            self.s[f'cert_candidates_{len(result)}'] += 1
            layer_sizes = dict(zip(agents, map(len, vertices)))
            nonempty = sum(len(bans) < layer_sizes[i] for i, bans in result)
            self.s[f'cert_nonempty_{nonempty}'] += 1
            if original is not None:
                original_live = sum(len(bans) < len(ids)
                                    for (_, bans), ids in zip(original, vertices))
                saved = original_live - len(result)
                self.s['adaptive_changed'] += int(saved > 0)
                self.s['adaptive_saved_children'] += saved
        if self.split_observer is not None:
            original = original if original is not None else _make_bans(
                agents, vertices, scores, minima, threshold, k, 'original', self.clock)
            alternatives = {'original': original,
                            'adaptive': _make_bans(agents, vertices, scores, minima,
                                                   threshold, k, 'adaptive', self.clock,
                                                   original, lower_scores)}
            self.split_observer(dict(k=k, agents=tuple(agents),
                                     vertices=vertices, scores=scores,
                                     current_scores=minima.copy(), threshold=threshold,
                                     bans=alternatives))
        return result
