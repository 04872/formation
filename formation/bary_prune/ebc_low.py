"""EBC/MC single-agent search on a directed motion-primitive lattice.

Times in the constraint set and the penalty callback identify the ending
time of a primitive and start at one, as in :mod:`curve_cbs`.
"""
from collections import Counter, deque
from heapq import heappop, heappush
from itertools import count
from time import perf_counter


def reverse_distances(lattice, goal):
    """Exact unconstrained distances to ``goal``, or infinity if unreachable."""
    distances = [float('inf')] * len(lattice.nodes)
    distances[goal] = 0
    queue = deque([goal])
    while queue:
        u = queue.popleft()
        for pid in lattice.incoming[u]:
            v = lattice.primitives[pid].start
            if distances[v] == float('inf'):
                distances[v] = distances[u] + 1
                queue.append(v)
    return distances


def ebc_search(lattice, start, goal, bans, bound, penalty, deadline, distances=None):
    """Find an EBC/MC path; fall back to a shortest path only if necessary.

    Paths are primitive-ID tuples. Their implicit suffix waits at the goal.
    A bounded path must obey all constraints, including those after ``bound``;
    its accumulated penalty includes every primitive through ``bound``.
    The fallback minimizes arrival time, ignoring soft penalties. Constraints
    are finite and use ``(time, -1, primitive_id)`` triples.
    """
    bound = int(bound)
    if bound < 0:
        raise ValueError('bound must be nonnegative')
    stats = Counter()
    d = reverse_distances(lattice, goal) if distances is None else distances
    if d[start] == float('inf'):
        return None, stats
    last_ban = max((t for t, _, _ in bans), default=0)
    goal_wait = lattice.wait[goal]

    def clock():
        if perf_counter() >= deadline:
            raise TimeoutError

    def goal_safe_after(t):
        return all((s, -1, goal_wait) not in bans for s in range(t + 1, last_ban + 1))

    def reconstruct(parent, state):
        result = []
        while parent[state] is not None:
            state, pid = parent[state]
            result.append(pid)
        result.reverse()
        while result and result[-1] == goal_wait:
            result.pop()
        return tuple(result)

    # Dijkstra within the EBC bound. Keep every reachable successor outside
    # the bound in the A* frontier, so fallback continues the same search.
    # Reaching the same (time, state) has an identical set of future paths;
    # only the least-conflicting bounded prefix is needed.
    serial = count()
    queue = []
    frontier = []
    best = {}
    parent = {(0, start): None}
    outside_seen = set()
    if d[start] <= bound:
        best[0, start] = 0
        heappush(queue, (0, d[start], 0, next(serial), start))
    else:
        outside_seen.add((0, start))
        heappush(frontier, (d[start], 0, next(serial), start))
    safe_at_bound = goal_safe_after(bound)
    while queue:
        clock()
        cost, _, t, _, u = heappop(queue)
        if cost != best.get((t, u)):
            continue
        stats['low_expanded'] += 1
        if t == bound and u == goal and safe_at_bound:
            return reconstruct(parent, (t, u)), stats
        nt = t + 1
        for pid in lattice.outgoing[u]:
            v = lattice.primitives[pid].end
            if (nt, -1, pid) in bans or d[v] == float('inf'):
                continue
            state = (nt, v)
            if nt + d[v] > bound:
                if state not in outside_seen:
                    outside_seen.add(state)
                    parent[state] = ((t, u), pid)
                    heappush(frontier, (nt + d[v], nt, next(serial), v))
                continue
            ncost = cost + penalty(nt, pid)
            if ncost < best.get(state, float('inf')):
                best[state] = ncost
                parent[state] = ((t, u), pid)
                heappush(queue, (ncost, d[v], nt, next(serial), v))

    # Continue with A* ordered by path length. Once past the last constraint,
    # a shortest simple suffix exists, giving a finite search horizon.
    stats['over_bound_searches'] += 1
    horizon = max(last_ban, bound) + len(lattice.nodes)
    while frontier:
        clock()
        _, t, _, u = heappop(frontier)
        stats['low_expanded'] += 1
        stats['over_bound_expanded'] += 1
        if u == goal and goal_safe_after(t):
            return reconstruct(parent, (t, u)), stats
        if t == horizon:
            continue
        nt = t + 1
        for pid in lattice.outgoing[u]:
            v = lattice.primitives[pid].end
            state = (nt, v)
            if ((nt, -1, pid) in bans or state in outside_seen
                    or d[v] == float('inf')):
                continue
            outside_seen.add(state)
            parent[state] = ((t, u), pid)
            heappush(frontier, (nt + d[v], nt, next(serial), v))
    return None, stats
