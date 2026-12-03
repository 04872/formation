"""Measure an affine split on the unchanged CT, without using it to steer search."""
import csv
import sys
from collections import Counter
from time import perf_counter

import numpy as np

from formation.bary_prune.cases import random_case
from formation.bary_prune.cbs import CBS


class InspectCBS(CBS):
    def conflict(self, paths):
        self.current_paths = paths
        self.current_conflict = super().conflict(paths)
        return self.current_conflict

    def rejected(self, constraints, T, k):
        if super().rejected(constraints, T, k):
            return True
        _, split = self.current_conflict
        if split[0][1][1] != -1:
            return False
        p = np.array([self.case.points[i][path[k]] for i, path in enumerate(self.current_paths)])
        vectors = self.fit.circuits @ (p - p[0])
        lengths = np.linalg.norm(vectors, axis=1)
        ids = np.flatnonzero(lengths > self.fit.epsilon + 1e-10)
        if not len(ids):
            return False
        j = ids[0]
        weights = self.fit.circuits[j]
        direction = vectors[j] / lengths[j]
        support = np.flatnonzero(weights)
        share = (lengths[j] - self.fit.epsilon * np.abs(weights).sum()) / len(support)
        stronger = newly_empty = False
        for i in support:
            vertices = self.layers(i, constraints[i], T)[k]
            correction = weights[i] * ((p[i] - vertices) @ direction)
            banned = correction < share - 1e-10
            stronger |= np.count_nonzero(banned) > 1
            newly_empty |= len(vertices) > 1 and bool(banned.all())
        self.counts['witness'] += 1
        self.counts['stronger'] += int(stronger)
        self.counts['newly_empty'] += int(newly_empty)
        return False


def main():
    writer = csv.writer(sys.stdout)
    writer.writerow(['T','status','old_expanded','four_member_witness','any_stronger_child',
                     'any_newly_empty_child'])
    for offset in [0, 2]:
        case = random_case(1, 5, 5, epsilon=.30)
        cbs = InspectCBS(case, True, perf_counter() + 120)
        cbs.counts = Counter()
        status, _, T = cbs.solve(offset)
        writer.writerow([T,status,cbs.s['ct_expanded'],cbs.counts['witness'],
                         cbs.counts['stronger'],cbs.counts['newly_empty']])


if __name__ == '__main__':
    main()
