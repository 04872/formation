"""Paper-based reconstruction of SCMP, not the unpublished author implementation.

The adapter passed to :func:`solve` supplies a common vehicle model.  All
poses and actions in the returned paths come directly from that adapter.
"""
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from math import atan2, cos, hypot, pi, sin
from time import perf_counter


def _angle(a, b):
    return abs(atan2(sin(a-b), cos(a-b)))


@dataclass
class _Node:
    pose: tuple
    time: int
    cost: float
    parent: object
    action: object


def _trace(node):
    poses, actions = [], []
    while node is not None:
        poses.append(node.pose)
        if node.parent is not None:
            actions.append(node.action)
        node = node.parent
    return list(reversed(poses)), list(reversed(actions))


def _pose_at(path, t):
    return path[0][min(t, len(path[0])-1)]


def _action_at(path, t, adapter):
    return path[1][t] if t < len(path[1]) else adapter.wait(_pose_at(path, t))


def solve(adapter, deadline, *, shape_reward=0.75, angular_weight=1.0,
          remote_distance=None):
    """Return a cooperative SCMP reconstruction, or a structured failure.

    Required adapter: starts, goals, offsets, actions(pose), wait(pose), step(pose, action),
    valid(pose, action), collide(pose1, action1, pose2, action2), key(pose),
    goal(pose, goal), distance(pose, goal), duration. Constraint checks and
    conflict detection use complete transitions, including a stationary tail.
    ``deadline`` is an absolute ``time.perf_counter()`` deadline.
    """
    starts, goals = adapter.starts, adapter.goals
    n = len(starts)
    serial = count()
    if remote_distance is None:
        remote_distance = 2 * adapter.distance(starts[0], adapter.step(starts[0], adapter.actions(starts[0])[0]))
    stats = {'low_expansions': 0, 'high_expansions': 0}

    def check_time():
        if perf_counter() >= deadline:
            raise TimeoutError

    def violates(i, node, action, constraints):
        return any(t == node.time and adapter.collide(node.pose, action, other, other_action)
                   for t, other, other_action in constraints[i])

    def low(constraints):
        # Each agent has its own OPEN/CLOSED.  OPEN stores individual search
        # trees: a batch is one expansion per unfinished agent, not one joint
        # state expansion. Shape is a search bias, not a hard feasibility test.
        opens, closed, best = [], [], []
        latest = list(starts)
        finished = [None] * n
        for i in range(n):
            root = _Node(starts[i], 0, 0., None, None)
            opens.append([(adapter.distance(starts[i], goals[i]), next(serial), root)])
            closed.append(set())
            best.append({(0, adapter.key(starts[i])): 0.})
        while any(p is None for p in finished):
            check_time()
            unfinished = [i for i in range(n) if finished[i] is None]
            first = min(unfinished, key=lambda i: adapter.distance(latest[i], goals[i]))
            order = [first] + [i for i in unfinished if i != first]
            ideal = None
            for i in order:
                heap = opens[i]
                while heap:
                    _, _, node = heappop(heap)
                    key = (node.time, adapter.key(node.pose))
                    if key not in closed[i]:
                        break
                else:
                    return None
                closed[i].add(key)
                stats['low_expansions'] += 1
                latest[i] = node.pose
                # A goal must also survive future constraints while parked.
                if adapter.goal(node.pose, goals[i]) and not any(
                    t >= node.time and adapter.collide(node.pose, adapter.wait(node.pose), p, a)
                    for t, p, a in constraints[i]
                ):
                    finished[i] = _trace(node)
                    if i == first:
                        ideal = node.pose
                    continue
                candidate_actions = adapter.actions(node.pose)
                if i == first and all(x is None for x in finished) and any(
                    hypot((latest[j][0]-latest[i][0]) - (adapter.offsets[j][0]-adapter.offsets[i][0]),
                          (latest[j][1]-latest[i][1]) - (adapter.offsets[j][1]-adapter.offsets[i][1])) > remote_distance
                    for j in range(n) if j != i
                ):
                    candidate_actions = (adapter.wait(node.pose),)
                candidates = []
                for action in candidate_actions:
                    if not adapter.valid(node.pose, action) or violates(i, node, action, constraints):
                        continue
                    pose = adapter.step(node.pose, action)
                    k = (node.time+1, adapter.key(pose))
                    if k in closed[i]:
                        continue
                    score = 0.
                    if i != first and ideal is not None:
                        target = (ideal[0] + adapter.offsets[i][0] - adapter.offsets[first][0],
                                  ideal[1] + adapter.offsets[i][1] - adapter.offsets[first][1])
                        score = ((pose[0]-target[0])**2 + (pose[1]-target[1])**2
                                 + angular_weight*_angle(pose[2], ideal[2]))
                    candidates.append((score, action, pose, k))
                preferred = min((c[0] for c in candidates), default=None)
                for score, action, pose, k in candidates:
                    cost = node.cost + 1.
                    # Paper rewards g of the child closest to the ideal.
                    if i != first and score == preferred:
                        cost *= shape_reward
                    if cost >= best[i].get(k, float('inf')):
                        continue
                    best[i][k] = cost
                    child = _Node(pose, node.time+1, cost, node, action)
                    f = cost + adapter.distance(pose, goals[i])
                    if i == first and candidate_actions == (adapter.wait(node.pose),):
                        f = 0.
                    heappush(heap, (f, next(serial), child))
                if not heap:
                    return None
                if i == first:
                    ideal = heap[0][2].pose
        return finished

    def conflict(paths):
        horizon = max(len(p[1]) for p in paths)
        # Include final stationary configuration, even for zero-length paths.
        for t in range(horizon + 1):
            check_time()
            for i in range(n):
                for j in range(i+1, n):
                    if adapter.collide(_pose_at(paths[i], t), _action_at(paths[i], t, adapter),
                                       _pose_at(paths[j], t), _action_at(paths[j], t, adapter)):
                        return t, i, j
        return None

    try:
        constraints = tuple(() for _ in range(n))
        paths = low(constraints)
        if paths is None:
            return {'success': False, 'reason': 'low_level_exhausted', **stats}
        queue = [(sum(len(p[1]) for p in paths), next(serial), constraints, paths)]
        while queue:
            check_time()
            _, _, constraints, paths = heappop(queue)
            c = conflict(paths)
            if c is None:
                return {'success': True, 'paths': paths, 'duration': adapter.duration, **stats}
            stats['high_expansions'] += 1
            t, i, j = c
            for a, b in ((i, j), (j, i)):
                new = list(constraints)
                ban = (t, _pose_at(paths[b], t), _action_at(paths[b], t, adapter))
                if ban in new[a]:
                    continue
                new[a] = new[a] + (ban,)
                new = tuple(new)
                replanned = low(new)
                if replanned is not None:
                    heappush(queue, (sum(len(p[1]) for p in replanned), next(serial), new, replanned))
        return {'success': False, 'reason': 'high_level_exhausted', **stats}
    except TimeoutError:
        return {'success': False, 'reason': 'timeout', **stats}


def solve_scmp(lat, template, starts, goals, deadline):
    """Run reconstructed SCMP on the shared lattice.

    ``starts`` and ``goals`` are node IDs.  Returns status, action-ID paths,
    maximum number of steps, and counters. All agents belong to one group.
    """
    from .ack_model import continuous_pair
    from .search import NumericalAmbiguity

    class Adapter:
        def __init__(self):
            self.starts = [tuple(lat.nodes[int(i)]) for i in starts]
            self.goals = [tuple(lat.nodes[int(i)]) for i in goals]
            self.offsets = template
            self.duration = lat.primitives[0].dt
            self.pair_cache = {}

        def key(self, pose):
            return lat.node(pose[0], pose[1], round(pose[2] / (pi/2)) % 4)

        def actions(self, pose):
            return tuple(lat.outgoing[self.key(pose)])

        def wait(self, pose):
            return lat.wait[self.key(pose)]

        def step(self, pose, action):
            return tuple(lat.nodes[lat.primitives[action].end])

        def valid(self, pose, action):
            return lat.primitives[action].start == self.key(pose)

        def distance(self, pose, goal):
            return hypot(pose[0]-goal[0], pose[1]-goal[1])/lat.spacing

        def goal(self, pose, goal):
            return self.key(pose) == self.key(goal)

        def collide(self, pose1, action1, pose2, action2):
            key = tuple(sorted((action1, action2)))
            if key not in self.pair_cache:
                def clock():
                    if perf_counter() >= deadline:
                        raise TimeoutError
                self.pair_cache[key] = continuous_pair(lat.primitives[action1],
                                                        lat.primitives[action2], clock=clock) is not None
            return self.pair_cache[key]

    try:
        adapter = Adapter()
        result = solve(adapter, deadline, remote_distance=2*lat.spacing)
    except NumericalAmbiguity:
        return 'numerical_ambiguity', None, None, {}
    if not result['success']:
        return result['reason'], None, None, {k:v for k,v in result.items() if k not in ('success','reason')}
    paths = [p[1] for p in result['paths']]
    horizon = max(map(len, paths), default=0)
    for i, path in enumerate(paths):
        final_state = lat.primitives[path[-1]].end if path else int(starts[i])
        path.extend([lat.wait[final_state]] * (horizon-len(path)))
    return 'success', paths, horizon, {k:v for k,v in result.items() if k not in ('success','paths','duration')}


def solve_scmp_case(case, deadline, lattice=None):
    """Build a lattice from a JSON-compatible case and run SCMP."""
    from .ack_model import build_ack_lattice, case_nodes
    from .search import NumericalAmbiguity
    try:
        if lattice is None:
            lattice = build_ack_lattice(case, deadline)
        starts = case_nodes(lattice, case['starts'])
        goals = case_nodes(lattice, case['goals'])
        status, paths, horizon, counters = solve_scmp(
            lattice, case['template'], starts, goals, deadline)
        return {'status': status, 'trajectories': paths, 'makespan': horizon,
                'metrics': counters}
    except TimeoutError:
        return {'status': 'timeout', 'trajectories': None, 'makespan': None,
                'metrics': {}}
    except NumericalAmbiguity as exc:
        return {'status': 'numerical_ambiguity', 'trajectories': None,
                'makespan': None, 'metrics': {'reason': str(exc)}}
