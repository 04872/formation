"""Frozen-round certified union learning and the multi-successor J+H control."""
import time
import numpy as np

from .geometry import robot_positions
from .history_graph import HistoryGraph


class _LocalSamples:
    def __init__(self, reference):
        self.reference = reference
        self.samples = []

    def add_sample(self, q, target, round_id):
        sample_id = len(self.samples)
        self.samples.append(dict(q=np.asarray(q, dtype=float).copy(), target=float(target),
                                 round=int(round_id), sample_id=sample_id,
                                 positions=robot_positions(np.asarray(q, dtype=float), self.reference)))
        return sample_id


class _HistoryBase:
    alpha = .5
    rho = .4

    def __init__(self, reference):
        self.reference = np.asarray(reference, dtype=float)
        self.model = _LocalSamples(self.reference)
        self.heuristic = HistoryGraph()
        self.round_id = 0
        self.goal = None

    def _prepare(self, goal, world, regions):
        if self.goal is not None and not np.array_equal(self.goal, goal):
            self.model.samples.clear()
        self.goal = np.asarray(goal, dtype=float).copy()
        self.heuristic.update(world)

    def _h(self, qs, goal):
        qs = np.asarray(qs, dtype=float).reshape(-1, 6)
        pos = robot_positions(qs, self.reference)
        target = robot_positions(np.asarray(goal), self.reference)
        distances = np.asarray(self.heuristic.distances(pos, target, details=False))
        fallback = not np.all(np.isfinite(distances))
        if fallback:
            distances = np.linalg.norm(pos - target[None, :, :], axis=2)
        h = np.linalg.norm(distances, axis=1) / np.sqrt(len(self.reference))
        h[np.all(qs == goal, axis=1)] = 0.
        return h, fallback

    @staticmethod
    def _choose(candidates, key):
        best = candidates[0]
        for candidate in candidates[1:]:
            if (candidate[key] < best[key] or
                (candidate[key] == best[key] and len(candidate['route']) > len(best['route'])
                 and candidate['route'][:len(best['route'])] == best['route'])):
                best = candidate
        return best

    def record_no_root(self, world, regions):
        self.heuristic.update(world)
        count = len(self.model.samples)
        evidence = dict(status='no_safe_nominal_root', round=self.round_id, candidate_count=0,
                        candidates=[], sample_id=None, model_samples_before=count, model_samples_after=count)
        self.round_id += 1
        return evidence

    def record_direct(self, root, goal, world, regions):
        self._prepare(goal, world, regions)
        count = len(self.model.samples)
        evidence = dict(status='direct_goal', round=self.round_id, selected_route=[0, -1],
                        batches=[], model_samples_before=count, model_samples_after=count,
                        update_order='no_batch_no_update')
        self.round_id += 1
        return evidence


class HistoryMultiRawDecision(_HistoryBase):
    """Use J+H with the same multi-successor sampling schedule; no learning."""
    def select(self, nodes, stats, goal, world, regions):
        start = time.perf_counter()
        self._prepare(goal, world, regions)
        before = len(self.model.samples)
        batches = stats.pop('multi_successor_batches', [])
        # All labels are computed against the same pre-round model.
        queries = []
        valid_batches = []
        for batch in batches:
            source = batch['source']
            actions = [a for a in batch['actions'] if a.get('source_cost') is not None]
            batch.update(source_q=nodes[source].q.tolist(), certified_count=len(actions),
                         sample_id=None, delta=None, coefficient=None)
            if not actions or np.array_equal(nodes[source].q, goal):
                continue
            first = len(queries)
            queries.extend([nodes[source].q] + [a['q'] for a in actions])
            valid_batches.append((batch, source, actions, first))
        routes = sorted(stats.get('candidate_full_routes', []), key=lambda route: route[-1])
        candidate_first = len(queries)
        queries.extend(nodes[r[-1]].q for r in routes)
        if queries:
            hs, fallback = self._h(queries, goal)
            frozen = np.zeros(len(queries))
        else:
            hs, frozen, fallback = np.array([]), np.array([]), False
        for batch, source, actions, first in valid_batches:
            end = first + len(actions) + 1
            batch_h, corrections = hs[first:end], frozen[first:end]
            values = batch_h + corrections
            for action, h, correction, value in zip(actions, batch_h[1:], corrections[1:], values[1:]):
                action.update(h=float(h), correction=float(correction), value=float(value),
                              bellman_score=float(action['source_cost'] + value))
            best = min(actions, key=lambda a: a['bellman_score'])
            delta = float(best['bellman_score'] - values[0])
            batch.update(source_h=float(batch_h[0]), source_correction=float(corrections[0]),
                         target=float(best['bellman_score']),
                         best_attempt=best['attempt'], delta=delta)
        baseline = list(stats.get('baseline_route', [0]))
        candidates = []
        if routes:
            qs = np.asarray([nodes[r[-1]].q for r in routes])
            corrections = np.zeros(len(qs))
            for route, h, correction in zip(routes, hs[candidate_first:], corrections):
                cost = float(nodes[route[-1]].cost)
                candidates.append(dict(endpoint=int(route[-1]), route=list(route), tree_cost=cost,
                                       h=float(h), correction=float(correction), original_score=cost+float(h),
                                       score=cost+float(h)+float(correction)))
            best, raw = self._choose(candidates, 'score'), self._choose(candidates, 'original_score')
            selected = best['route']
        else:
            selected, raw = baseline, None
        evidence = dict(status='history_multi_raw', round=self.round_id,
                        batches=batches, candidates=candidates, candidate_count=len(candidates), selected_route=selected,
                        selected_endpoint=int(selected[-1]), baseline_route=baseline,
                        frontend_baseline_endpoint=int(baseline[-1]), raw_baseline_route=raw['route'] if raw else None,
                        baseline_endpoint=raw['endpoint'] if raw else int(selected[-1]),
                        model_samples_before=before, model_samples_after=len(self.model.samples),
                        alpha=self.alpha, rho=self.rho, current_regions=len(regions),
                        update_order='evaluate_without_learning',
                        heuristic_fallback=bool(fallback), selection_seconds=time.perf_counter()-start)
        self.round_id += 1
        return selected, evidence


class HistoryMultiUnionDecision(_HistoryBase):
    """Learn from the union of certified direct motions at each actively sampled source."""
    def __init__(self, reference, approximator='kernel_frozen', member_rms=False, function_reg=False, fourier=False, fourier_length=.4):
        super().__init__(reference)
        if approximator not in ('kernel_frozen', 'mlp'):
            raise ValueError('approximator must be kernel_frozen or mlp')
        self.approximator = approximator
        self.learning_rate = .05
        self.fourier = bool(fourier)
        self.fourier_length = float(fourier_length)
        if not np.isfinite(self.fourier_length) or self.fourier_length <= 0:
            raise ValueError('Fourier length must be finite and positive')
        self.fourier_count = 32
        self.fourier_seed = 314159
        self.member_rms = bool(member_rms or fourier)
        self.function_reg = bool(function_reg)
        self.anchor_capacity = 128
        self.anchor_radius = .4
        self.anchor_learning_rate = .01
        if (self.member_rms or self.function_reg) and approximator != 'mlp':
            raise ValueError('MLP options require the MLP approximator')
        covariance = self.reference.T @ self.reference / len(self.reference)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        self.reference_sqrt = (eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.))) @ eigenvectors.T
        self.fourier_basis = (np.random.default_rng(self.fourier_seed).normal(0., 1. / self.fourier_length, (6, self.fourier_count)) if self.fourier else None)
        if approximator == 'mlp':
            self._reset_network()

    def _reset_network(self):
        rng = np.random.default_rng  # independent of the planner RNG
        input_dim = 2 * self.fourier_count if self.fourier else 6
        self.w1 = rng(1729).normal(0., 1. / np.sqrt(input_dim), (input_dim, 16))
        self.b1 = np.zeros(16)
        self.w2 = np.zeros(16)
        self.b2 = 0.
        self.anchors = []
        self.anchor_seen = 0
        self.anchor_rng = np.random.default_rng(2718)

    def _prepare(self, goal, world, regions):
        if self.approximator == 'mlp' and self.goal is not None and not np.array_equal(self.goal, goal):
            self._reset_network()
        super()._prepare(goal, world, regions)

    def _features(self, qs, goal):
        differences = np.asarray(qs, dtype=float).reshape(-1, 6) - np.asarray(goal)
        if self.member_rms:
            x = np.concatenate((differences[:, :2],
                (differences[:, 2:].reshape(-1, 2, 2) @ self.reference_sqrt).reshape(-1, 4)), axis=1)
            if self.fourier:
                angles = x @ self.fourier_basis
                return np.concatenate((np.cos(angles), np.sin(angles)), axis=1) / np.sqrt(self.fourier_count)
            return x
        return differences / np.array([40., 40., 1., 1., 1., 1.])

    def _predict_kernel(self, qs, goal, regions):
        qs = np.asarray(qs, dtype=float).reshape(-1, 6)
        if not self.model.samples or not regions:
            return np.zeros(len(qs))
        # Avoid testing every retained sample against every current corridor.
        positions = robot_positions(qs, self.reference)
        sample_positions = np.asarray([s['positions'] for s in self.model.samples])
        output = np.zeros(len(qs))
        for i, pos in enumerate(positions):
            if np.array_equal(qs[i], goal):
                continue
            distances = np.linalg.norm(sample_positions - pos, axis=(1, 2)) / np.sqrt(len(self.reference))
            ids = np.flatnonzero(distances < self.rho)
            if not len(ids):
                continue
            compatible = np.zeros((len(ids), len(self.reference)), dtype=bool)
            for h, b in regions:
                inside = np.all(pos @ np.asarray(h).T <= np.asarray(b) + 1e-9, axis=1)
                compatible |= inside & np.all(sample_positions[ids] @ np.asarray(h).T <= np.asarray(b) + 1e-9, axis=2)
            ids = ids[np.all(compatible, axis=1)]
            weights = (1. - distances[ids] / self.rho) ** 2
            output[i] = np.dot(weights, [self.model.samples[j]['target'] for j in ids])
        return output

    def _predict(self, qs, goal, regions):
        if self.approximator != 'mlp':
            return self._predict_kernel(qs, goal, regions)
        x = self._features(qs, goal)
        hidden = np.tanh(x @ self.w1 + self.b1)
        result = hidden @ self.w2 + self.b2
        result[np.all(np.asarray(qs).reshape(-1, 6) == np.asarray(goal), axis=1)] = 0.
        return result

    def _gradient_step(self, x, error, rate):
        """One gradient step on mean half-squared error, with frozen targets."""
        h = np.tanh(x @ self.w1 + self.b1)
        err = error / len(x)
        old_w2 = self.w2.copy()
        grad_w2 = h.T @ err
        dh = err[:, None] * old_w2 * (1. - h * h)
        self.w1 -= rate * (x.T @ dh)
        self.b1 -= rate * dh.sum(axis=0)
        self.w2 -= rate * grad_w2
        self.b2 -= rate * err.sum()

    def _add_anchors(self, qs):
        for q in qs:
            self.anchor_seen += 1
            if len(self.anchors) < self.anchor_capacity:
                self.anchors.append(np.asarray(q).copy())
            else:
                i = int(self.anchor_rng.integers(self.anchor_seen))
                if i < self.anchor_capacity:
                    self.anchors[i] = np.asarray(q).copy()

    def _train_mlp(self, pending, goal):
        if not pending:
            return dict(training_sources=0, anchor_count=0, reservoir_size=len(self.anchors),
                        bellman_loss_before=None, bellman_loss_proposal=None, bellman_loss_after=None,
                        anchor_rms_before=None, anchor_rms_proposal=None, anchor_rms_after=None)
        qs = np.asarray([q for _, q, _ in pending])
        x = self._features(qs, goal)
        old = self._predict(qs, goal, [])
        deltas = np.asarray([delta for _, _, delta in pending])
        target = old + deltas
        anchor_q = np.empty((0, 6))
        if self.function_reg and self.anchors:
            all_q = np.asarray(self.anchors)
            old_pos = robot_positions(all_q, self.reference)
            new_pos = robot_positions(qs, self.reference)
            distance = np.linalg.norm(old_pos[:, None] - new_pos[None], axis=(2, 3)) / np.sqrt(len(self.reference))
            anchor_q = all_q[np.all(distance > self.anchor_radius, axis=1)]
        anchor_old = self._predict(anchor_q, goal, []) if len(anchor_q) else np.array([])
        loss = lambda prediction: float(np.mean((prediction - target)**2) / 2.)
        diagnostics = dict(training_sources=len(qs), anchor_count=len(anchor_q), reservoir_size_before=len(self.anchors),
                           bellman_loss_before=loss(old), anchor_rms_before=0. if len(anchor_q) else None)
        self._gradient_step(x, -deltas, self.learning_rate)
        proposal = self._predict(qs, goal, [])
        diagnostics['bellman_loss_proposal'] = loss(proposal)
        if len(anchor_q):
            anchor_proposal = self._predict(anchor_q, goal, [])
            diagnostics['anchor_rms_proposal'] = float(np.sqrt(np.mean((anchor_proposal-anchor_old)**2)))
            self._gradient_step(self._features(anchor_q, goal), anchor_proposal-anchor_old, self.anchor_learning_rate)
            anchor_after = self._predict(anchor_q, goal, [])
            diagnostics['anchor_rms_after'] = float(np.sqrt(np.mean((anchor_after-anchor_old)**2)))
        else:
            diagnostics.update(anchor_rms_proposal=None, anchor_rms_after=None)
        diagnostics['bellman_loss_after'] = loss(self._predict(qs, goal, []))
        if self.function_reg:
            self._add_anchors(qs)
        diagnostics['reservoir_size'] = len(self.anchors)
        diagnostics['reservoir_seen'] = self.anchor_seen
        return diagnostics

    def select(self, nodes, stats, goal, world, regions):
        start = time.perf_counter()
        self._prepare(goal, world, regions)
        before = len(self.model.samples)
        batches = stats.pop('multi_successor_batches', [])
        tree_edges = stats.pop('multi_union_edges', [])
        sources = {}
        for batch in batches:
            source = batch['source']
            entry = sources.setdefault(source, dict(source=source, source_q=nodes[source].q.tolist(),
                                                     batch_ids=[], actions={}))
            entry['batch_ids'].append(batch['batch_id'])
            batch['certified_count'] = sum(a.get('source_cost') is not None for a in batch['actions'])
            for action in batch['actions']:
                if action.get('source_cost') is None or np.array_equal(action['q'], nodes[source].q):
                    continue
                q = np.asarray(action['q'], dtype=float)
                key = q.tobytes()
                candidate = entry['actions'].setdefault(key, dict(q=q.tolist(), cost=float(action['source_cost']),
                                                                  active=[], tree=[]))
                candidate['active'].append(dict(batch_id=batch['batch_id'], attempt=action['attempt'],
                                                cost=float(action['source_cost']),
                                                inserted_node=action.get('inserted_node'),
                                                selected_parent=action.get('selected_parent')))
        for edge in tree_edges:
            source = edge['source']
            if source not in sources or np.array_equal(edge['q'], nodes[source].q):
                continue
            q = np.asarray(edge['q'], dtype=float)
            candidate = sources[source]['actions'].setdefault(q.tobytes(), dict(q=q.tolist(), cost=edge['cost'], active=[], tree=[]))
            candidate['tree'].append(edge)
        routes = sorted(stats.get('candidate_full_routes', []), key=lambda route: route[-1])
        # Use exactly the same union of unique query configurations in both modes.
        queries, query_index = [], {}
        def add_query(q):
            q = np.asarray(q, dtype=float)
            key = q.tobytes()
            if key not in query_index:
                query_index[key] = len(queries)
                queries.append(q)
            return query_index[key]
        for entry in sources.values():
            entry['source_query'] = add_query(entry['source_q'])
            for action in entry['actions'].values():
                action['query'] = add_query(action['q'])
        candidate_queries = [add_query(nodes[r[-1]].q) for r in routes]
        if queries:
            hs, fallback = self._h(queries, goal)
            frozen = self._predict(queries, goal, regions)
        else:
            hs, frozen, fallback = np.array([]), np.array([]), False
        pending = []
        rows = []
        for source, entry in sources.items():
            actions = list(entry.pop('actions').values())
            source_idx = entry.pop('source_query')
            source_h, source_correction = float(hs[source_idx]), float(frozen[source_idx])
            for action in actions:
                i = action.pop('query')
                action.update(h=float(hs[i]), correction=float(frozen[i]),
                              score=float(action['cost'] + hs[i] + frozen[i]))
            active = [a for a in actions if a['active']]
            active_best = min(active, key=lambda a: a['score']) if active else None
            union_best = min(actions, key=lambda a: a['score']) if actions else None
            chosen = union_best
            source_value = source_h + source_correction
            skip = 'goal' if np.array_equal(nodes[source].q, goal) else 'empty' if chosen is None else None
            entry.update(active_count=len(active), union_count=len(actions),
                         tree_only_count=sum(not a['active'] for a in actions),
                         tree_only_supervision=bool(not active and union_best),
                         source_h=source_h, source_correction=source_correction,
                         active_target=active_best['score'] if active_best else None,
                         active_delta=active_best['score']-source_value if active_best else None,
                         union_target=union_best['score'] if union_best else None,
                         union_delta=union_best['score']-source_value if union_best else None,
                         best_active_q=active_best['q'] if active_best else None,
                         best_union_q=union_best['q'] if union_best else None,
                         best_active_cost=active_best['cost'] if active_best else None,
                         best_union_cost=union_best['cost'] if union_best else None,
                         best_active_node_ids=sorted({x['inserted_node'] for x in active_best['active'] if x['inserted_node'] is not None}) if active_best else [],
                         best_union_node_ids=sorted({x['inserted_node'] for x in union_best['active'] if x['inserted_node'] is not None} | {x['target'] for x in union_best['tree']}) if union_best else [],
                         best_active_displacement=float(np.linalg.norm(np.asarray(active_best['q'])-nodes[source].q)) if active_best else None,
                         best_union_displacement=float(np.linalg.norm(np.asarray(union_best['q'])-nodes[source].q)) if union_best else None,
                         actions=actions, skip=skip, sample_id=None, coefficient=None)
            if skip is None:
                pending.append((entry, nodes[source].q.copy(), chosen['score'] - source_value))
            rows.append(entry)
        training_diagnostics = None
        if self.approximator == 'mlp':
            training_diagnostics = self._train_mlp(pending, goal)
        else:
            for entry, q, delta in pending:
                coefficient = self.alpha * delta
                entry['coefficient'] = float(coefficient)
                entry['sample_id'] = self.model.add_sample(q, coefficient, self.round_id)
        if pending:
            after = self._predict([q for _, q, _ in pending], goal, regions)
            for (entry, _, _), correction in zip(pending, after):
                entry['source_correction_after'] = float(correction)
                entry['source_value_after'] = entry['source_h'] + float(correction)
        baseline = list(stats.get('baseline_route', [0]))
        candidates = []
        if routes:
            candidate_qs = np.asarray([nodes[r[-1]].q for r in routes])
            updated = frozen[candidate_queries]
            for route, i, correction in zip(routes, candidate_queries, updated):
                cost, h = float(nodes[route[-1]].cost), float(hs[i])
                candidates.append(dict(endpoint=int(route[-1]), route=list(route), tree_cost=cost,
                                       h=h, correction=float(correction), original_score=cost+h,
                                       score=cost+h+float(correction)))
            best, raw = self._choose(candidates, 'score'), self._choose(candidates, 'original_score')
            selected = best['route']
        else:
            selected, raw = baseline, None
        evidence = dict(status='history_multi_union_' + self.approximator,
                        round=self.round_id, batches=batches, sources=rows, certified_tree_edges=tree_edges,
                        query_count=len(queries), candidates=candidates, candidate_count=len(candidates),
                        selected_route=selected, selected_endpoint=int(selected[-1]), baseline_route=baseline,
                        frontend_baseline_endpoint=int(baseline[-1]), raw_baseline_route=raw['route'] if raw else None,
                        baseline_endpoint=raw['endpoint'] if raw else int(selected[-1]),
                        model_samples_before=before, model_samples_after=len(self.model.samples),
                        alpha=self.alpha, rho=self.rho, current_regions=len(regions),
                        update_order='freeze_union_queries_then_update_then_select_with_frozen_values',
                        approximator=self.approximator, training_sources=len(pending),
                        learning_rate=self.learning_rate if self.approximator == 'mlp' else None,
                        training_diagnostics=training_diagnostics,
                        mlp_config={'layers': [2 * self.fourier_count if self.fourier else 6, 16, 1], 'fourier': self.fourier, 'fourier_frequency_count': self.fourier_count if self.fourier else None, 'fourier_length_m': self.fourier_length if self.fourier else None, 'fourier_seed': self.fourier_seed if self.fourier else None, 'fourier_formula': 'concat(cos(xB),sin(xB))/sqrt(m); B~N(0,1/length^2), no 2pi' if self.fourier else None, 'hidden_init': 'normal std=1/sqrt(fan_in)', 'output_init': 'zero', 'activation': 'tanh', 'input_scale': ('member_rms_1m' if self.member_rms else [40., 40., 1., 1., 1., 1.]), 'member_rms': self.member_rms, 'function_reg': self.function_reg, 'anchor_capacity': self.anchor_capacity if self.function_reg else None, 'anchor_radius_m': self.anchor_radius if self.function_reg else None, 'anchor_step_size': self.anchor_learning_rate if self.function_reg else None, 'anchor_reservoir_seed': 2718 if self.function_reg else None, 'seed': 1729, 'goal_zero': 'explicit terminal override', 'loss': 'mean half squared error', 'steps': 'one Bellman plus one anchor when available' if self.function_reg else 1} if self.approximator == 'mlp' else None,
                        heuristic_fallback=bool(fallback), selection_seconds=time.perf_counter()-start)
        self.round_id += 1
        return selected, evidence
