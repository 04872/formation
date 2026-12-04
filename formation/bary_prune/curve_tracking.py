"""Differential-drive replay and independent continuous-time trajectory audit.

Clearance bounds use midpoint disks enclosing each constant-twist segment.
The affine error is the minimum, over all affine maps, of the largest Euclidean
member error.  Its continuous upper bound follows from its 1-Lipschitz property
under the maximum displacement of any member.
"""
import math

import clarabel
import numpy as np
from scipy.sparse import csc_matrix


WHEEL_BASE = 0.30
WHEEL_RADIUS = 0.075
WHEEL_RIM_LIMIT = 1.2


def _pose(q, v, w, t):
    x, y, yaw = q
    a = yaw + w * t
    if abs(w) < 1e-12:
        return np.array([x + v*t*math.cos(yaw), y + v*t*math.sin(yaw), a])
    return np.array([x + v/w*(math.sin(a)-math.sin(yaw)),
                     y - v/w*(math.cos(a)-math.cos(yaw)), a])


def _wrap(a):
    return (a + math.pi) % (2*math.pi) - math.pi


class _AffineError:
    def __init__(self, template):
        self.design = np.column_stack((np.ones(len(template)), template))
        n = len(template)
        a = np.zeros((n, 3, 7))
        a[:, 0, -1] = -1
        a[:, 1, :3] = self.design
        a[:, 2, 3:6] = self.design
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-9
        self.solver = clarabel.DefaultSolver(csc_matrix((7, 7)), np.eye(7)[-1],
                                            csc_matrix(a.reshape(-1, 7)), np.zeros(3*n),
                                            [clarabel.SecondOrderConeT(3) for _ in range(n)], settings)

    def upper(self, points):
        # An explicitly evaluated feasible map supplies an upper bound even if
        # the solver terminates with a small primal feasibility tolerance.
        points = points - points[:1]
        b = np.zeros((len(points), 3))
        b[:, 1:] = points
        self.solver.update(b=b.ravel())
        result = self.solver.solve()
        if str(result.status) not in ('Solved', 'AlmostSolved'):
            raise RuntimeError(f'affine audit solver failed: {result.status}')
        beta = np.asarray(result.x[:6]).reshape(2, 3).T
        return float(np.linalg.norm(points - self.design @ beta, axis=1).max())


def _clearances(xy, bounds, circles, boxes, radius):
    xmin, xmax, ymin, ymax = bounds
    boundary = float(np.min(np.stack((xy[:, 0]-xmin, xmax-xy[:, 0],
                                      xy[:, 1]-ymin, ymax-xy[:, 1]))) - radius)
    pair = math.inf
    for i in range(len(xy)):
        if i:
            pair = min(pair, float(np.linalg.norm(xy[i]-xy[:i], axis=1).min()) - 2*radius)
    circle = min((float(np.linalg.norm(xy - [cx, cy], axis=1).min()) - cr - radius
                  for cx, cy, cr in circles), default=math.inf)
    box = math.inf
    for x0, x1, y0, y1 in boxes:
        dx = np.maximum(np.maximum(x0-xy[:, 0], 0), xy[:, 0]-x1)
        dy = np.maximum(np.maximum(y0-xy[:, 1], 0), xy[:, 1]-y1)
        box = min(box, float(np.hypot(dx, dy).min()) - radius)
    return np.array([pair, circle, box, boundary])


def track_and_audit(lattice, paths, template, epsilon, radius, bounds, circles, boxes, *, control_dt=.02):
    """Replay synchronized primitive paths; return JSON-compatible metrics and arrays.

    Each path contains one primitive ID per common time layer.  The controller
    uses Kanayama body-frame tracking with exact ZOH differential-drive motion,
    scaling both wheel speeds together when either exceeds the rim-speed limit.
    Initial disturbances are deterministic, nonzero and member-dependent.
    Continuous certificates are conservative, and a failed certificate may be
    inconclusive even when sampled points are clear.
    """
    template = np.asarray(template, dtype=float)
    n = len(paths)
    if n < 3 or template.shape != (n, 2) or np.linalg.matrix_rank(np.column_stack((np.ones(n), template))) != 3:
        raise ValueError('template must contain at least three non-collinear planar points')
    if control_dt <= 0 or radius < 0 or epsilon < 0 or not paths[0] or any(len(p) != len(paths[0]) for p in paths):
        raise ValueError('invalid control period, radius, epsilon, or synchronized paths')
    circles = list(circles)
    boxes = list(boxes)
    sequences = [[lattice.primitives[int(k)] for k in path] for path in paths]
    horizon = len(paths[0])
    planned_peak_rim = max(max(abs(p.v - WHEEL_BASE*p.w/2), abs(p.v + WHEEL_BASE*p.w/2))
                           for seq in sequences for p in seq)
    for k in range(horizon):
        layer = [seq[k] for seq in sequences]
        if any(abs(p.dt-layer[0].dt) > 1e-10 for p in layer) or layer[0].dt <= 0:
            raise ValueError('primitive durations must match across each layer')
        if k and any(seq[k-1].end != seq[k].start for seq in sequences):
            raise ValueError('primitive paths must be connected')
    fit = _AffineError(template)
    ref0 = np.array([seq[0].pose(0) for seq in sequences])
    actual = ref0.copy()
    for i in range(n):
        actual[i] += [.012*math.cos(1.7*i+.3), .012*math.sin(1.7*i+.3), .025*(-1)**i]
    times, refs, acts = [0.], [ref0], [actual.copy()]
    clearance_names = ('inter_robot', 'circle', 'box', 'boundary')
    sample_min = np.full((2, 4), np.inf)
    continuous_min = np.full((2, 4), np.inf)
    affine_sample = np.zeros(2)
    affine_upper = np.zeros(2)
    saturation = 0
    total_commands = 0
    max_rim_requested = 0.
    max_rim_applied = 0.
    now = 0.

    def sample(qs):
        for j, q in enumerate(qs):
            sample_min[j] = np.minimum(sample_min[j], _clearances(q[:, :2], bounds, circles, boxes, radius))
            affine_sample[j] = max(affine_sample[j], fit.upper(q[:, :2]))

    sample((ref0, actual))
    for k in range(horizon):
        duration = sequences[0][k].dt
        steps = max(1, math.ceil(duration/control_dt))
        h = duration/steps
        for s in range(steps):
            t = s*h
            ref = np.array([seq[k].pose(t) for seq in sequences])
            vr = np.array([seq[k].v for seq in sequences])
            wr = np.array([seq[k].w for seq in sequences])
            controls = np.empty((n, 2))
            for i in range(n):
                dx, dy = ref[i, :2] - actual[i, :2]
                c, sn = math.cos(actual[i, 2]), math.sin(actual[i, 2])
                ex, ey = c*dx + sn*dy, -sn*dx + c*dy
                et = _wrap(ref[i, 2] - actual[i, 2])
                v = vr[i]*math.cos(et) + 1.5*ex
                w = wr[i] + 2.5*vr[i]*ey + 2.0*math.sin(et)
                wheels = np.array([v - WHEEL_BASE*w/2, v + WHEEL_BASE*w/2])
                peak = float(np.max(np.abs(wheels)))
                max_rim_requested = max(max_rim_requested, peak)
                scale = min(1., WHEEL_RIM_LIMIT/peak) if peak else 1.
                saturation += int(scale < 1.)
                total_commands += 1
                wheels *= scale
                max_rim_applied = max(max_rim_applied, float(np.max(np.abs(wheels))))
                controls[i] = [(wheels[0]+wheels[1])/2, (wheels[1]-wheels[0])/WHEEL_BASE]
            mid_ref = np.array([seq[k].pose(t+h/2) for seq in sequences])
            mid_act = np.array([_pose(actual[i], *controls[i], h/2) for i in range(n)])
            for j, (mid, speeds) in enumerate(((mid_ref, vr), (mid_act, controls[:, 0]))):
                travel = np.abs(speeds)*h/2
                margin = float(np.max(travel))
                # Pairwise distance can shrink by at most two maximum travels.
                lower = _clearances(mid[:, :2], bounds, circles, boxes, radius) - [2*margin, margin, margin, margin]
                continuous_min[j] = np.minimum(continuous_min[j], lower)
                affine_upper[j] = max(affine_upper[j], fit.upper(mid[:, :2]) + margin)
            actual = np.array([_pose(actual[i], *controls[i], h) for i in range(n)])
            end_t = duration if s == steps-1 else (s+1)*h
            ref_end = np.array([seq[k].pose(end_t) for seq in sequences])
            now += h
            times.append(now); refs.append(ref_end); acts.append(actual.copy())
            sample((ref_end, actual))
    refs, acts = np.asarray(refs), np.asarray(acts)
    position_error = np.linalg.norm(acts[-1, :, :2]-refs[-1, :, :2], axis=1)
    heading_error = np.abs(_wrap(acts[-1, :, 2]-refs[-1, :, 2]))
    tracking_error = np.linalg.norm(acts[:, :, :2]-refs[:, :, :2], axis=2)
    def finite(value):
        return None if not math.isfinite(float(value)) else float(value)
    audits = {}
    for j, name in enumerate(('planned', 'tracked')):
        audits[name] = {
            'sampled_min_clearance_m': {key: finite(value) for key, value in zip(clearance_names, sample_min[j])},
            'continuous_clearance_lower_bound_m': {key: finite(value) for key, value in zip(clearance_names, continuous_min[j])},
            'sampled_max_affine_error_upper_m': float(affine_sample[j]),
            'continuous_affine_error_upper_m': float(affine_upper[j]),
            'certified': bool(np.all(continuous_min[j] > 0) and affine_upper[j] <= epsilon),
        }
    audits['planned']['wheel_speed_feasible'] = bool(planned_peak_rim <= WHEEL_RIM_LIMIT + 1e-12)
    audits['planned']['certified'] = bool(audits['planned']['certified'] and audits['planned']['wheel_speed_feasible'])
    goal_ok = bool(np.max(position_error) <= .05 and np.max(heading_error) <= math.radians(5))
    metrics = {'planned': audits['planned'], 'tracked': audits['tracked'], 'goal_reached': goal_ok,
               'success': bool(audits['planned']['certified'] and audits['tracked']['certified'] and goal_ok),
               'max_position_tracking_error_m': float(tracking_error.max()),
               'goal_position_error_max_m': float(position_error.max()),
               'goal_heading_error_max_rad': float(heading_error.max()),
               'wheel_saturated_commands': saturation, 'wheel_total_commands': total_commands,
               'wheel_saturation_fraction': saturation/total_commands,
               'max_planned_wheel_rim_speed_m_s': float(planned_peak_rim),
               'max_requested_wheel_rim_speed_m_s': max_rim_requested,
               'max_applied_wheel_rim_speed_m_s': max_rim_applied,
               'wheel_radius_m': WHEEL_RADIUS, 'wheel_base_m': WHEEL_BASE,
               'wheel_rim_speed_limit_m_s': WHEEL_RIM_LIMIT, 'duration_s': now}
    return metrics, {'time': np.asarray(times), 'reference': refs, 'actual': acts}
