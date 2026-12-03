"""Route-graph benchmarks for the barycentric branch-pruning experiment.

The random cases are ordinary public 2-D grid roadmaps.  Every member gets
the same grid translated by its template point, while nodes and edges that
would collide with a circular obstacle are removed.  The constructed family
is a small explicit graph with a three-edge fast branch and a four-edge slow
branch.  It is useful for checking the pruning logic without supplying a
formation trajectory.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Case:
    name: str
    template: np.ndarray
    points: tuple[np.ndarray, ...]
    neighbors: tuple[tuple[np.ndarray, ...], ...]
    start: tuple[int, ...]
    goal: tuple[int, ...]
    obstacles: np.ndarray  # (m, 3): x, y, radius
    bounds: tuple[float, float, float, float]
    radius: float
    epsilon: float
    dt: float
    metadata: dict

    @property
    def n(self) -> int:
        return len(self.points)


def _add_edge(adj: list[list[int]], a: int, b: int) -> None:
    if a == b: return
    if b not in adj[a]: adj[a].append(b)
    if a not in adj[b]: adj[b].append(a)


def _template(n: int) -> np.ndarray:
    """Return a separated template, n=4 rectangular and n>=5 triangular."""
    if n == 3:
        return np.array([[-1., -.5],[1., -.5],[0., 1.]])
    if n == 4:
        return np.array([[-1., -1.], [1., -1.], [-1., 1.], [1., 1.]])
    if n == 5:
        return np.array([[-2.0, -1.5], [2.0, -1.5], [0., 2.0], [-.70, .05], [.70, .05]])
    # A deliberately growing triangle.  The first three points define the unique maximum-area
    # affine basis.  Interior points (2+2i,0) remain pairwise separated, and
    # the scale L grows with n so that all of them remain in the triangle.
    L = float(2 * n + 3)
    tri = np.array([[0., -L], [0., L], [L, 0.]])
    interior = np.array([[2. + 2. * i, 0.] for i in range(n - 3)])
    pts = np.vstack((tri, interior))
    return pts - pts.mean(axis=0, keepdims=True)


def _grid_graph(template: np.ndarray, obstacles: np.ndarray, *, cols: int,
                rows: int, step: float, radius: float):
    centers = np.array([(x * step, y * step) for x in range(cols) for y in range(rows)], float)
    start_center = np.array([0., (rows - 1) * step / 2])
    goal_center = np.array([(cols - 1) * step, (rows - 1) * step / 2])
    start_id = int(np.argmin(np.linalg.norm(centers - start_center, axis=1)))
    goal_id = int(np.argmin(np.linalg.norm(centers - goal_center, axis=1)))
    all_points, all_neighbours = [], []
    for r in template:
        points = centers + r
        if len(obstacles):
            delta = points[:, None, :] - obstacles[None, :, :2]
            good = np.all(np.sum(delta * delta, axis=2) >= (obstacles[None, :, 2] + radius - 1e-9) ** 2, axis=1)
        else:
            good = np.ones(len(points), dtype=bool)
        adj = [[] for _ in range(len(points))]
        index = {(x, y): x * rows + y for x in range(cols) for y in range(rows)}
        edge_u, edge_v = [], []
        for x in range(cols):
            for y in range(rows):
                u = index[x, y]
                if not good[u]: continue
                for dx, dy in ((1, 0), (0, 1)):
                    xx, yy = x + dx, y + dy
                    if xx >= cols or yy >= rows: continue
                    w = index[xx, yy]
                    if good[w]: edge_u.append(u); edge_v.append(w)
        if edge_u and len(obstacles):
            a, b = points[np.asarray(edge_u)], points[np.asarray(edge_v)]
            d = b - a
            t = np.clip(np.sum((obstacles[None, :, :2] - a[:, None]) * d[:, None], axis=2) /
                        np.maximum(np.sum(d * d, axis=1)[:, None], 1e-12), 0., 1.)
            q = a[:, None] + t[:, :, None] * d[:, None]
            clear = np.all(np.sum((q - obstacles[None, :, :2]) ** 2, axis=2) >=
                           (obstacles[None, :, 2] + radius - 1e-9) ** 2, axis=1)
            edge_u = np.asarray(edge_u)[clear]; edge_v = np.asarray(edge_v)[clear]
        for u, w in zip(edge_u, edge_v):
            _add_edge(adj, int(u), int(w))
        all_points.append(points); all_neighbours.append(tuple(np.asarray(a, int) for a in adj))
    return tuple(all_points), tuple(all_neighbours), tuple([start_id] * len(template)), tuple([goal_id] * len(template))


def random_case(seed: int, density: int = 12, n: int = 4, *, cols: int = 7,
                rows: int = 5, step: float = 1.0, epsilon: float = .10,
                dt: float = 1.0, template: np.ndarray | None = None) -> Case:
    """Generate a public 4-neighbour grid instance with certified edges."""
    if n < 3: raise ValueError("n must be at least 3")
    template = _template(n) if template is None else np.asarray(template, dtype=float)
    if template.shape != (n, 2):
        raise ValueError("one planar template point per robot is required")
    rng = np.random.default_rng(seed); radius = .10
    xmin, xmax = -1., cols * step + 1.; ymin, ymax = -1., rows * step + 1.
    obs = []
    attempts = 0
    endpoint_template = np.vstack((_template(4),_template(5),template))
    endpoint_points = np.vstack((endpoint_template + [0., (rows - 1) * step / 2],
                                 endpoint_template + [(cols - 1) * step, (rows - 1) * step / 2]))
    while len(obs) < int(density) and attempts < 10000:
        attempts += 1; q = np.array([rng.uniform(2.5, max(2.51, cols * step - 2.5)), rng.uniform(.5, rows * step - .5)])
        rr = float(rng.uniform(.16, .28))
        if (all(np.linalg.norm(q - p) > rr + radius + .12 for p in endpoint_points)
                and all(np.linalg.norm(q - np.asarray(o[:2])) > rr + float(o[2]) + .08 for o in obs)):
            obs.append([q[0], q[1], rr])
    if len(obs) != int(density):
        raise ValueError("unable to pack the requested pillar count in the specified area")
    obstacles = np.asarray(obs, float).reshape(-1, 3)
    points, neighbours, start, goal = _grid_graph(template, obstacles, cols=cols, rows=rows, step=step, radius=radius)
    return Case(name=f"random_grid_seed{seed}_n{n}_m{density}", template=template, points=points,
                neighbors=neighbours, start=start, goal=goal, obstacles=obstacles,
                bounds=(xmin + float(np.min(template[:, 0])), xmax + float(np.max(template[:, 0])),
                        ymin + float(np.min(template[:, 1])), ymax + float(np.max(template[:, 1]))),
                radius=radius, epsilon=float(epsilon), dt=float(dt),
                metadata={"family": "public_grid_cylinder_forest", "seed": int(seed), "density": int(density),
                          "cols": int(cols), "rows": int(rows), "step": float(step), "wait_edges": "caller adds self transitions"})


def constructed_case(n: int = 4, *, epsilon: float = .05, dt: float = 1.0) -> Case:
    """Explicit fast 3-edge and slow 4-edge route graph.

    The fast branch is s -> one of u-/u+ -> v -> goal.  All 2^n choices of
    the u nodes are geometrically legal.  At v, one interior member is shifted
    by .65 m and the remaining members stay nominal, creating the affine
    inconsistency to be caught by the pruning certificate.  The slow branch
    s -> p -> q -> w -> goal is the common nominal bypass.
    """
    if n < 4: raise ValueError("constructed_case requires n >= 4")
    template = _template(n); radius = .08; obstacles = np.empty((0, 3), float)
    points=[]; neighbours=[]; starts=[]; goals=[]
    outlier = 3 if n >= 5 else n - 1
    for i, r in enumerate(template):
        # Common x progression, with all template coordinates retained.
        s=np.array([0., 0.])+r; u0=np.array([1., -.02])+r; u1=np.array([1., .02])+r
        v=np.array([2., 0.])+r; w=np.array([3., 0.])+r; g=np.array([4., 0.])+r
        if i == outlier: v = v + np.array([0., .65])
        p=np.array([s, u0, u1, v, w, g]); a=[[], [], [], [], [], []]
        _add_edge(a,0,1); _add_edge(a,0,2); _add_edge(a,1,3); _add_edge(a,2,3); _add_edge(a,3,5)
        # Explicit nominal four-edge bypass, with separate nodes p,q,w.
        p2=np.array([.75,0.])+r; q=np.array([1.5,0.])+r; w2=np.array([2.5,0.])+r
        p=np.vstack((p, p2, q, w2)); a.extend([[], [], []]); _add_edge(a,0,6); _add_edge(a,6,7); _add_edge(a,7,8); _add_edge(a,8,5)
        points.append(p); neighbours.append(tuple(np.asarray(x,int) for x in a)); starts.append(0); goals.append(5)
    xy = np.vstack(points)
    bounds = (xy[:,0].min()-1,xy[:,0].max()+1,xy[:,1].min()-1,xy[:,1].max()+1)
    return Case(name=f"constructed_n{n}", template=template, points=tuple(points), neighbors=tuple(neighbours),
                start=tuple(starts), goal=tuple(goals), obstacles=obstacles, bounds=bounds, radius=radius,
                epsilon=float(epsilon), dt=float(dt), metadata={"family":"explicit_affine_inconsistent_fast_branch",
                "fast_hops":3,"slow_hops":4,"all_fast_u_combinations":2**n,"v_outlier_member":outlier,
                "v_outlier_offset":.65,"wait_edges":"caller adds self transitions"})

