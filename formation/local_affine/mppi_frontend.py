"""Local affine RRT* guidance adapter for the distributed MPPI backend."""
from itertools import combinations
import numpy as np
from .geometry import certify_edge, robot_positions, shape_valid
from .rrt import plan
from formation.paper_formation.config import RADIUS, DT
from formation.paper_formation.formation import fit_q, valid_shape


def actual_join_safe(actual, target, regions):
    """Check continuous straight-line joins in single convex regions and pair clearance."""
    for start,end in zip(actual,target):
        if not any(np.all(H@start<=b+1e-9) and np.all(H@end<=b+1e-9) for H,b in regions):
            return False
    for i,j in combinations(range(len(actual)),2):
        d=actual[i]-actual[j];change=(target[i]-target[j])-d
        denominator=change@change
        u=np.clip(-(d@change)/denominator,0,1) if denominator else 0.
        if np.linalg.norm(d+u*change)<2*RADIUS+.08:return False
    return True


def select_measured_root(states, assignment, geometry, mode, previous_shape, regions):
    """Return the closest certified root among measured and fallback fits."""
    from scipy.optimize import minimize

    actual = np.asarray(states)[:, :2]
    ref = geometry.centered_reference
    assigned = ref[assignment]
    fit_leader = fit_q(states, assignment, geometry)
    fit_a = fit_leader[2:].reshape(2, 2)
    fitted = fit_leader.copy()
    fitted[:2] -= fit_a @ ref[geometry.leader_slot]

    def make_root(a):
        return np.r_[(actual - assigned @ a.T).mean(axis=0), a.ravel()]

    def valid(q):
        return (shape_valid(q, mode) and valid_shape(q, geometry) and
                actual_join_safe(actual, robot_positions(q, ref)[assignment], regions))

    def error(q):
        return float(np.mean(np.sum((robot_positions(q, ref)[assignment] - actual)**2, axis=1)))

    if valid(fitted):
        return fitted, fit_leader, 'fitted'

    candidates = []
    def add(source, q):
        if np.all(np.isfinite(q)) and valid(q):
            candidates.append((error(q), source, q.copy()))

    # Singular-value projection preserves measured principal axes and centroid.
    # Correct reflection by flipping the smallest singular direction.
    u, singular, vt = np.linalg.svd(fit_a)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    projected = (u * np.clip(singular, .42001, 1.34999)) @ vt
    if mode == 'uniform':
        projected = np.eye(2) * np.clip(np.trace(fit_a)/2, .42001, 1.34999)
    projected_root = make_root(projected)
    projected_source = 'measured_svd' if mode != 'uniform' else 'measured_uniform'
    covariance = assigned.T @ assigned
    isotropic = np.allclose(covariance, np.eye(2) * np.trace(covariance) / 2,
                            rtol=1e-10, atol=1e-12)
    # With isotropic reference covariance, the singular-value projection is
    # the least-squares optimum; a safe valid projection needs no solver.
    if (mode == 'uniform' or isotropic) and valid(projected_root):
        return projected_root, fit_leader, projected_source
    add(projected_source, projected_root)

    old = np.asarray(previous_shape)
    old_centroid = make_root(old)
    old_anchored = np.r_[actual[0] - old @ assigned[0], old.ravel()]
    add('previous_reference', old_anchored)
    add('previous_reference_centroid', old_centroid)

    # Choose, per member, a current convex SFC containing its actual position.
    # The selected region is the one closest to the projected measured target.
    # A numerical solution is always checked again against the exact predicates.
    targets = robot_positions(projected_root, ref)[assignment]
    chosen = []
    for start, target in zip(actual, targets):
        eligible = [(np.asarray(h), np.asarray(b)) for h, b in regions
                    if np.all(np.asarray(h) @ start <= np.asarray(b) + 1e-9)]
        if not eligible:
            chosen = []
            break
        chosen.append(min(eligible, key=lambda hb: float(np.maximum(hb[0] @ target - hb[1], 0).max(initial=0))))

    if chosen:
        def unpack(x):
            if mode == 'uniform':
                return np.r_[x[:2], x[2], 0., 0., x[2]]
            return x

        def inequalities(x):
            q = unpack(x)
            a = q[2:].reshape(2, 2)
            sv = np.linalg.svd(a, compute_uv=False)
            target = robot_positions(q, ref)[assignment]
            values = [sv[-1] - .420001, 1.349999 - sv[0], np.linalg.det(a) - 1e-8,
                      1.499999 - abs(a[0, 1]) - abs(a[1, 0])]
            for p, (h, b) in zip(target, chosen):
                values.extend(b - h @ p - 1e-8)
            for i, j in combinations(range(len(actual)), 2):
                d = actual[i] - actual[j]
                change = (target[i] - target[j]) - d
                den = change @ change
                u = np.clip(-(d @ change) / den, 0., 1.) if den else 0.
                values.append(np.linalg.norm(d + u * change) - (2 * RADIUS + .080001))
            return np.asarray(values)

        seeds = [projected_root, old_centroid, fitted]
        for seed in seeds:
            if mode == 'uniform':
                x0 = np.r_[seed[:2], np.clip(np.trace(seed[2:].reshape(2, 2))/2, .42001, 1.34999)]
            else:
                x0 = seed
            result = minimize(lambda x: error(unpack(x)), x0, method='SLSQP',
                              constraints=[{'type': 'ineq', 'fun': inequalities}],
                              options={'maxiter': 80, 'ftol': 1e-9})
            add('measured_constrained', unpack(result.x))

    if candidates:
        _, source, root = min(candidates, key=lambda item: item[0])
        return root, fit_leader, source
    return None, fit_leader, 'no_safe_nominal_root'


class RRTMPPIFrontend:
    """Plan in centered coordinates; return leader-anchored configurations."""
    def __init__(self, mode, rng, geometry, iterations=250, reference_speed=.55,
                 history_multi_raw=False, history_union_mlp=False, history_union_kernel_frozen=False,
                 mlp_member_rms=False, mlp_function_reg=False, mlp_fourier=False, mlp_fourier_length=.4):
        if (mlp_member_rms or mlp_function_reg or mlp_fourier) and not history_union_mlp:
            raise ValueError('MLP options require history_union_mlp')
        if sum(map(bool, (history_multi_raw, history_union_mlp, history_union_kernel_frozen))) > 1:
            raise ValueError('history decision modes are mutually exclusive')
        self.mode=mode;self.rng=rng;self.geometry=geometry
        self.iterations=iterations;self.reference_speed=reference_speed
        self.previous_shape=np.eye(2)
        self.history_decision = None
        self.use_multi_union = bool(history_union_mlp or history_union_kernel_frozen)
        self.use_multi_residual = bool(history_multi_raw or self.use_multi_union)
        if self.use_multi_union:
            from .history_local_residual import HistoryMultiUnionDecision
            self.history_decision = HistoryMultiUnionDecision(
                geometry.centered_reference, approximator='mlp' if history_union_mlp else 'kernel_frozen',
                member_rms=mlp_member_rms, function_reg=mlp_function_reg,
                fourier=mlp_fourier, fourier_length=mlp_fourier_length)
        elif history_multi_raw:
            from .history_local_residual import HistoryMultiRawDecision
            self.history_decision = HistoryMultiRawDecision(geometry.centered_reference)

    def plan(self, states, assignment, goal_center, world, regions):
        geom=self.geometry;ref=geom.centered_reference
        root, fit_leader, source = select_measured_root(states, assignment, geom, self.mode,
                                                         self.previous_shape, regions)
        goal=np.r_[goal_center,np.eye(2).ravel()]
        if root is None:
            result={'status':'no_safe_nominal_root','root_source':source,'tree':[],
                    'root_leader':fit_leader.tolist(),'actual_fit_root':fit_leader.tolist()}
            if self.history_decision is not None:
                result['statistics']={'history_decision':self.history_decision.record_no_root(world, regions)}
            return np.empty((0,6)),result
        A=root[2:].reshape(2,2)
        leader_q=root.copy();leader_q[:2]+=A@ref[geom.leader_slot]
        if certify_edge(root,goal,regions,ref) is not None:
            nodes=[];route=[];stats={'direct_goal':True}
            if self.history_decision is not None:
                stats['history_decision'] = self.history_decision.record_direct(root, goal, world, regions)
            vertices=[root.copy(),goal.copy()]
        else:
            nodes, route, stats = plan(
                root, goal, ref, regions, world, self.rng, self.mode, self.iterations,
                collect_history_candidates=self.history_decision is not None,
                multi_successor=self.use_multi_residual, collect_union_edges=self.use_multi_union)
            if self.history_decision is not None:
                selected, evidence = self.history_decision.select(nodes, stats, goal, world, regions)
                # The tree and candidate evidence already contain endpoint
                # IDs; avoid exporting duplicate complete branch lists.
                stats.pop('candidate_full_routes')
                stats.pop('baseline_route')
                stats['history_decision'] = evidence
                route = [int(index) for index in selected]
            vertices=[nodes[i].q.copy() for i in route]
            if len(vertices)>1 and certify_edge(vertices[-1],goal,regions,ref) is not None:
                vertices.append(goal.copy())
        if len(vertices)<2:
            return np.empty((0,6)),{'status':'no_rrt_route','root_source':source,'tree':[],'statistics':stats,'root_leader':leader_q.tolist(),'actual_fit_root':fit_leader.tolist()}
        samples=[vertices[0]]
        for a,b in zip(vertices[:-1],vertices[1:]):
            displacement=np.linalg.norm(robot_positions(b,ref)-robot_positions(a,ref),axis=1).max()
            count=max(1,int(np.ceil(displacement/(self.reference_speed*DT))))
            samples.extend(a+(b-a)*(j/count) for j in range(1,count+1))
        centered=np.asarray(samples);leader=centered.copy()
        leader[:,:2]+=np.einsum('nij,j->ni',centered[:,2:].reshape(-1,2,2),ref[geom.leader_slot])
        # Include vertices even when their timing falls between nominal steps.
        self.previous_shape=root[2:].reshape(2,2).copy()
        return leader,{'status':'ok','root_source':source,'statistics':stats,'route':route,'root_leader':leader_q.tolist(),'actual_fit_root':fit_leader.tolist(),
                       'vertices_centered':[q.tolist() for q in vertices],
                       'tree':[{'q':n.q.tolist(),'parent':n.parent,'cost':n.cost,'edge_cost':n.edge_cost} for n in nodes],
                       'reference_speed_m_s':self.reference_speed,'assignment_policy':'fixed_current'}
