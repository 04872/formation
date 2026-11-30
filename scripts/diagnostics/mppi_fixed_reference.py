#!/usr/bin/env python3
"""Reproduce the original run and fork its UAV controller at four real replans."""
import copy
import inspect
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from formation.paper_formation import simulation as sim
from formation.paper_formation.formation import positions
from formation.paper_formation.uav_dynamics import integrate_uav
from formation.paper_formation.uav_mppi import DistributedUAVMPPI

BASE = Path('results/three_routes/mlp_critic_u_500s/kernel/rrt_affine/seed_0')
OUT = Path('results/three_routes/mppi_tracking_u/fixed_reference')
TIMES = (20, 240, 300, 400)
original = DistributedUAVMPPI.step
saved = np.load(BASE / 'trajectory.npz')
planning = json.loads((BASE / 'planning.json').read_text())
results = {}


def member_path(second, geometry):
    path = np.asarray(planning['paths'][second])
    if len(path) == 0:
        return None
    assignment = np.asarray(planning['assignments'][second])
    return np.asarray([positions(q, geometry)[assignment] for q in path])


def margins(x, world, radius):
    xy = x[..., :2]
    # True rectangle surfaces and 0.2 m interior border wall.
    wall = np.min(np.stack((xy[...,0]-.2, 49.8-xy[...,0], xy[...,1]-.2, 39.8-xy[...,1])),axis=0)
    for x0,y0,x1,y1 in world.rectangles:
        dx = np.maximum(np.maximum(x0-xy[...,0], 0), xy[...,0]-x1)
        dy = np.maximum(np.maximum(y0-xy[...,1], 0), xy[...,1]-y1)
        inside = (xy[...,0]>=x0)&(xy[...,0]<=x1)&(xy[...,1]>=y0)&(xy[...,1]<=y1)
        d = np.hypot(dx,dy)
        d[inside] = -np.minimum.reduce((xy[...,0][inside]-x0,x1-xy[...,0][inside],xy[...,1][inside]-y0,y1-xy[...,1][inside]))
        wall = np.minimum(wall,d)
    pairs = np.stack([np.linalg.norm(x[:,i,:3]-x[:,j,:3],axis=1) for i in range(x.shape[1]) for j in range(i)])
    return dict(obstacle_surface_clearance_min_m=float(wall.min()-radius), member_surface_clearance_min_m=float(pairs.min()-2*radius), member_center_distance_min_m=float(pairs.min()))


def branch(controller, state, world, fixed, geometry, start, mode):
    ctl = copy.deepcopy(controller)
    world = copy.deepcopy(world)
    state = state.copy()
    horizon = ctl.horizon
    duration = max(10., (len(fixed)-1)*.2 + 5.)
    ticks = int(np.ceil(duration/.2))
    actual = [state.copy()]
    refs = []
    for k in range(ticks):
        if k:
            world.observe(state[:,:2])
        if mode == 'fixed':
            path, offset = fixed, k
        else:
            path = member_path(start + k//5, geometry)
            offset = k % 5
            if path is None:
                path = np.repeat(state[None,:,:2], horizon, axis=0)
                offset = 0
        indices = np.minimum(np.arange(horizon)+offset,len(path)-1)
        guidance = np.concatenate((path[indices], np.ones((horizon, len(state), 1))),axis=2)
        refs.append(guidance[0].copy())
        command = original(ctl,state,guidance,lambda xyz: world.clearance(xyz[...,:2]),optimize_now=(k%5==0))
        for _ in range(10):
            state = integrate_uav(state,command,.02)
            actual.append(state.copy())
    return np.asarray(actual), np.asarray(refs), duration


def run_capture(controller, state, frame):
    t = int(round(frame['tick']*.2))
    geometry, world = frame['geometry'], frame['world']
    fixed = np.asarray(frame['target_path']).copy()
    live_q = np.asarray(frame['path'])
    recorded_q = np.asarray(planning['paths'][t])
    path_max = float(np.max(np.abs(live_q-recorded_q))) if live_q.shape == recorded_q.shape else None
    print(f'CAPTURE {t}s: path points={len(fixed)} replay difference={path_max}',flush=True)
    first = {}
    for mode in ('fixed','recorded'):
        actual, refs, duration = branch(controller,state,world,fixed,geometry,t,mode)
        saved_first = saved['uav_states'][t*50:t*50+51]
        first_error = float(np.max(np.abs(actual[:51]-saved_first)))
        end_tick = (len(fixed)-1)*10
        end_pos = fixed[-1]
        e1 = np.linalg.norm(actual[50,:,:2]-fixed[min(5,len(fixed)-1)],axis=1)
        end_error = np.linalg.norm(actual[end_tick,:,:2]-end_pos,axis=1)
        hold_index = min(end_tick+250,len(actual)-1)
        hold_error = np.linalg.norm(actual[hold_index,:,:2]-end_pos,axis=1)
        delta = actual[-1,:,:2]-actual[0,:,:2]
        ref_delta = fixed[-1]-fixed[0]
        first[mode] = dict(duration_s=duration, first_second_max_abs_state_difference_to_saved=first_error,
            per_member_error_at_1s_m=e1.tolist(), end_reference_time_s=(len(fixed)-1)*.2,
            per_member_error_at_fixed_end_time_m=end_error.tolist(), per_member_error_after_fixed_end_hold_5s_m=hold_error.tolist(),
            actual_member_displacement_m=delta.tolist(), reference_member_displacement_m=ref_delta.tolist(),
            actual_member_path_length_m=np.linalg.norm(np.diff(actual[:,:,:2],axis=0),axis=2).sum(axis=0).tolist(),
            **margins(actual,world,float(saved['robot_radius'])))
        np.savez_compressed(OUT / f'window_{t}_{mode}.npz', actual=actual[:,:, :3], reference=refs[:,:,:2], fixed_reference=fixed)
        print(f'  {mode}: 1s diff={first_error:.3g} end error={end_error.max():.3f} hold error={hold_error.max():.3f}',flush=True)
    results[str(t)] = dict(live_saved_path_max_abs_difference=path_max, modes=first)
    (OUT/'summary.json').write_text(json.dumps(results,indent=2))


def hook(self, states, guidance, clearance, optimize_now=True):
    frame = inspect.currentframe().f_back.f_locals
    if frame.get('tick',-1) in [int(t/.2) for t in TIMES] and optimize_now:
        run_capture(self,states,frame)
    return original(self,states,guidance,clearance,optimize_now)

if __name__ == '__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    DistributedUAVMPPI.step = hook
    sim.simulate('history_deadend','affine',0,obstacle_count=50,map_seed=1,formation='triangle6',formation_spacing=3.5,pillar_width=.3,start_center=[5.,20.],goal_center=[45.,20.],frontend='rrt',rrt_iterations=250,dynamics='uav',replan_period=1.,backend_period=1.,execution_dt=.02,max_time=401.,stagnation_timeout=32.,history_union_kernel_frozen=True,progress=True)
