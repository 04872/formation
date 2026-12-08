#!/usr/bin/env python3
"""Run a matched swept-band closed loop and audit continuous executed segments.

Example: ../env-rebuilt/bin/python scripts/experiments/validate_swept_band_mpc.py
  --map obstacle_cluster --out-dir results/swept_band_mpc/current
  --baseline results/swept_band_diagnosis/obstacle_cluster_L3.5_C10_N22_GNone.json
"""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import LineString, Point, box
from shapely.ops import unary_union
from formation import ObstacleClusterConfig, RightAngleCorridorConfig
from scripts.experiments.run_swept_band_rollout_v2 import build_pipeline, map_extent


def audit(states, cfg, map_type):
    xy = np.asarray(states, dtype=float)[:, :, :2]
    bounds = box(-cfg.width_m/2, -cfg.height_m/2, cfg.width_m/2, cfg.height_m/2)
    if map_type == 'obstacle_cluster':
        obstacles = [(box(x-w/2, y-h/2, x+w/2, y+h/2), 0, f'rectangle({x},{y})')
                     for (x,y),w,h in cfg.rectangular_obstacles]
        obstacles += [(Point(x,y), r, f'circle({x},{y})') for (x,y),r in cfg.circular_obstacles]
        free = bounds
    else:
        w = cfg.corridor_width/2
        free = unary_union([box(-cfg.width_m/2, cfg.horizontal_center_y-w, cfg.corner_x, cfg.horizontal_center_y+w),
                            box(cfg.vertical_center_x-w, cfg.corner_y, cfg.vertical_center_x+w, cfg.height_m/2)]).intersection(bounds)
        obstacles = []
    best = (float('inf'), None, None, None)
    pair = (float('inf'), None, None, None)
    for k in range(len(xy)-1):
        for i in range(xy.shape[1]):
            line = LineString([xy[k,i], xy[k+1,i]])
            # Outside free space is already a violation; distance to its boundary alone is insufficient.
            d = line.distance(free.boundary) if free.covers(line) else 0.0
            best = min(best, (d-cfg.robot_radius, k, i, 'free_space_boundary'))
            for geom, radius, name in obstacles:
                best = min(best, (line.distance(geom)-radius-cfg.robot_radius, k, i, name))
        for i,j in combinations(range(xy.shape[1]),2):
            relative = LineString([xy[k,i]-xy[k,j], xy[k+1,i]-xy[k+1,j]])
            pair = min(pair, (relative.distance(Point(0,0)), k, i, j))
    return {'obstacle_disc_margin_m': best[0], 'obstacle_segment': best[1],
            'obstacle_robot': best[2], 'obstacle_name': best[3],
            'pair_center_distance_m': pair[0], 'pair_segment': pair[1], 'pair_robots': list(pair[2:]),
            'collision_free': best[0] >= 0 and pair[0] >= 2*cfg.robot_radius,
            'method': 'continuous linear segments; analytic rectangle/circle and map/free-space boundary'}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--map', choices=['obstacle_cluster', 'right_angle_corridor'], default='obstacle_cluster')
    p.add_argument('--max-replans', type=int, default=22)
    p.add_argument('--centerline-controls', type=int, default=10,
                   help='number of piecewise Bézier centerline control points (default: 10)')
    p.add_argument('--require-safe-arrival', action='store_true',
                   help='return a nonzero exit code unless the goal is reached without continuous collisions')
    p.add_argument('--out-dir', type=Path, default=ROOT/'results/swept_band_mpc')
    p.add_argument('--baseline', type=Path, help='matched prior JSON with states array')
    p.add_argument('--source-revision', help='revision for an exported source tree without .git')
    args = p.parse_args()
    if args.max_replans <= 0: p.error('--max-replans must be positive')
    if args.centerline_controls < 3: p.error('--centerline-controls must be at least 3')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    ctx = build_pipeline(args.map, 3.5, goal_tolerance=None, max_replans=args.max_replans,
                         replan_interval=10, centerline_controls=args.centerline_controls)
    trace, md, mpc = ctx['trace'], ctx['map_data'], ctx['mpc_config']
    states = np.asarray([[(s.x,s.y,s.yaw) for s in group] for group in trace.state_history])
    cfg = ObstacleClusterConfig() if args.map == 'obstacle_cluster' else RightAngleCorridorConfig()
    references = [np.asarray([[s.position_xy for s in traj.samples] for traj in ref.robot_trajectories]).transpose(1,0,2).tolist() for ref in trace.reference_history]
    tracking, formation_distance_error = [], []
    slots_by_name = {f.name: f.slots for f in ctx['formations']}
    for cycle, (ref, start, end) in enumerate(zip(references, trace.metadata['cycle_start_indices'], trace.metadata['cycle_end_indices'])):
        a = np.asarray(ref)
        # Each boundary state belongs to the next cycle; include the last endpoint once.
        n = end-start + int(cycle == len(references)-1)
        actual = states[start:start+n,:,:2]
        tracking.extend(np.linalg.norm(actual-a[:n],axis=2).tolist())
        slots = slots_by_name[trace.reference_history[cycle].formation_name]
        pairs = list(combinations(range(len(slots)),2))
        desired = np.sort([np.linalg.norm(slots[i]-slots[j]) for i,j in pairs])
        for frame in actual:
            distances = np.sort([np.linalg.norm(frame[i]-frame[j]) for i,j in pairs])
            formation_distance_error.append((distances-desired).tolist())
    audit_result = audit(states,cfg,args.map)
    tolerance = max(mpc.v_max * mpc.dt * 2.0, 0.20)
    metrics = trace.metadata['metrics']
    result = {'map':args.map, 'config':asdict(cfg), 'max_replans':args.max_replans, 'replan_interval':10,
              'created_utc':datetime.now(timezone.utc).isoformat(), 'command':sys.argv,
              'thread_environment':{k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')},
              'git_head':args.source_revision or subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
              'git_status':('exported tree; validation CLI added' if args.source_revision else
                            subprocess.check_output(['git','status','--short'], cwd=ROOT, text=True)),
              'mpc_config':asdict(mpc),
              'preview_distance_m':3.5, 'centerline_control_points':args.centerline_controls, 'goal_tolerance_m':tolerance,
              'goal_criterion':'formation centroid distance to goal <= goal_tolerance_m',
              'goal_distance_m':trace.metadata['goal_distance'], 'stop_reason':trace.metadata['stop_reason'],
              'reached_goal':trace.metadata['reached_goal'], 'original_success':metrics['success'],
              'continuous_safe_arrival':bool(trace.metadata['reached_goal'] and audit_result['collision_free']),
              'continuous_audit':audit_result, 'replanning_cycles':trace.metadata['replanning_cycles'],
              'initial_robot_states': [asdict(s) for s in trace.state_history[0]],
              'mpc_fallback_count':metrics['mpc_fallback_count'], 'tracking_mean_m':float(np.mean(tracking)) if tracking else None,
              'tracking_max_m':float(np.max(tracking)) if tracking else None, 'states':states.tolist(),
              'formation_pair_distance_error_mean_m':float(np.mean(np.abs(formation_distance_error))) if formation_distance_error else None,
              'formation_pair_distance_error_max_m':float(np.max(np.abs(formation_distance_error))) if formation_distance_error else None,
              'formation_pair_distance_error_method':'sorted pair distances versus selected formation slots, assignment independent',
              'formation_pair_distance_errors_m':formation_distance_error,
              'tracking_errors_by_robot':tracking, 'reference_xy_by_cycle':references,
              'global_path':ctx['global_path'].waypoints_xy, 'metadata':trace.metadata,
              'sampled_obstacle_clearance':trace.min_obstacle_clearances,
              'sampled_pair_distance':trace.min_pairwise_distances}
    if baseline:
        b = np.asarray(baseline['states'])
        result['baseline_path'] = str(args.baseline.resolve())
        if 'initial_robot_states' in baseline:
            if result['initial_robot_states'] != baseline['initial_robot_states']:
                raise ValueError('baseline full initial state differs')
            result['baseline_same_initial_state'] = True
        else:
            # Historical diagnosis stores x/y/yaw only; velocity fields are unavailable.
            if not np.array_equal(states[0], b[0]):
                raise ValueError('baseline initial pose differs')
            result['baseline_same_initial_state'] = None
            result['baseline_initial_state_note'] = 'Historical baseline lacks initial v and omega; pose matched, full state cannot be verified.'
        result['baseline_continuous_audit'] = audit(b,cfg,args.map)
    out = args.out_dir / f'{args.map}.json'
    out.write_text(json.dumps(result, indent=2, default=lambda x: x.item() if isinstance(x,np.generic) else x.tolist()))
    fig, ax = plt.subplots(figsize=(9,7), constrained_layout=True)
    ax.imshow(md.occupancy, origin='lower', extent=map_extent(md), cmap='gray_r', interpolation='nearest', alpha=.7)
    colors = ['tab:blue','tab:orange','tab:green','tab:red']
    for i in range(states.shape[1]):
        ax.plot(states[:,i,0],states[:,i,1],color=colors[i%len(colors)],label=f'robot {i+1}')
        if baseline: ax.plot(b[:,i,0],b[:,i,1],color=colors[i%len(colors)],ls='--',alpha=.65)
    ax.scatter(*md.goal_xy, marker='*', color='black', s=90, label='goal')
    ax.set(title=f'{args.map}: current (solid)' + (' vs baseline (dashed)' if baseline else ''), aspect='equal', xlabel='x [m]', ylabel='y [m]')
    ax.legend(fontsize=8)
    fig.savefig(args.out_dir/f'{args.map}.png',dpi=160)
    plt.close(fig)
    print(json.dumps({k:result[k] for k in ('goal_tolerance_m','goal_distance_m','stop_reason','original_success','continuous_safe_arrival','continuous_audit','replanning_cycles','mpc_fallback_count','tracking_mean_m','tracking_max_m')},indent=2),flush=True)
    print(f'raw results: {out.resolve()}',flush=True)
    if args.require_safe_arrival and not result['continuous_safe_arrival']:
        return 1
    return 0

if __name__ == '__main__': sys.exit(main())
