import math
from time import perf_counter

import numpy as np

from formation.bary_prune.ack_model import (Vehicle, build_ack_lattice,
    continuous_pair, obstacle_clear, solve_ours, trajectory_metrics)
from formation.bary_prune.curve_lattice import Primitive


def test_body_sweep_and_rectangle_shape():
    car=Vehicle()
    p=Primitive(0,0,0,0,0,0,0,car.duration)
    q=Primitive(0,0,0,0,0,car.width*0.9,0,car.duration)
    assert continuous_pair(p,q,car) is not None
    q=Primitive(0,0,0,0,0,car.width*1.1,0,car.duration)
    assert continuous_pair(p,q,car) is None
    moving=Primitive(0,0,car.max_speed,0,-.5,0,0,car.duration)
    assert not obstacle_clear(moving,[-2,2,-2,2],[(0,0,.02)],[],car)


def test_ack_lattice_and_common_validation():
    case={'template':[[0,0],[0,.5],[.5,0],[.5,.5]],
          'starts':[[0,0,0],[0,.5,0],[.5,0,0],[.5,.5,0]],
          'goals':[[.5,0,0],[.5,.5,0],[1,0,0],[1,.5,0]],
          'bounds':[-1,2,-1,1.5], 'circles':[], 'boxes':[], 'spacing':.5}
    deadline=perf_counter()+20
    lat=build_ack_lattice(case,deadline)
    for p in lat.primitives:
        end=lat.nodes[p.end]
        assert np.allclose(p.pose(p.dt)[:2],end[:2])
        assert abs(math.remainder(p.pose(p.dt)[2]-end[2],2*math.pi))<1e-8
        assert p.v != 0 or p.w == 0
    result=solve_ours(case,.1,deadline,lat)
    assert result['status']=='success'
    metrics=trajectory_metrics(case,lat,result['trajectories'],.1,deadline)
    assert metrics['safe'] and metrics['pass_e010'] and metrics['pass_e023']
    assert metrics['affine_max_upper'] < .1
    assert metrics['duration_s'] == Vehicle().duration


def test_safe_trajectory_can_fail_affine():
    case={'template':[[0,0],[0,.5],[.5,0],[.5,.5]],
          'starts':[[0,0,0],[0,.5,0],[.5,0,0],[1,1,0]],
          'goals':[[0,0,0],[0,.5,0],[.5,0,0],[1,1,0]],
          'bounds':[-1,2,-1,2], 'circles':[], 'boxes':[], 'spacing':.5}
    deadline=perf_counter()+20
    lat=build_ack_lattice(case,deadline)
    result=trajectory_metrics(case,lat,[[],[],[],[]],.1,deadline)
    assert result['safe'] is True
    assert result['pass_e010'] is False and result['pass_e023'] is True
    assert result['affine_max_lower'] > .1


def test_scmp_layer_and_sample_metrics_use_paper_normalization():
    case={'template':[[0,0],[0,.5],[.5,0],[.5,.5]],
          'starts':[[0,0,0],[0,.5,0],[.5,0,0],[1,1,0]],
          'goals':[[0,0,0],[0,.5,0],[.5,0,0],[1,1,0]],
          'bounds':[-1,2,-1,2], 'circles':[], 'boxes':[], 'spacing':.5}
    deadline=perf_counter()+20
    lat=build_ack_lattice(case,deadline)
    result=trajectory_metrics(case,lat,[[],[],[],[]],.1,deadline)
    # Three non-self residual pairs each appear in both orders.
    expected=6*math.sqrt(.5**2+.5**2)/16
    assert math.isclose(result['cd_layer_mean_m'],expected)
    assert math.isclose(result['cd_sample_mean_m'],expected)
    assert result['ad_layer_mean_rad']==0


def test_scmp_ad_uses_arithmetic_heading_mean():
    poses=[[0,0,0],[0,1,math.pi/2],[1,0,math.pi],[1,1,3*math.pi/2]]
    case={'template':[[0,0],[0,1],[1,0],[1,1]],'starts':poses,'goals':poses,
          'bounds':[-1,2,-1,2], 'circles':[], 'boxes':[], 'spacing':.5}
    deadline=perf_counter()+20
    lat=build_ack_lattice(case,deadline)
    result=trajectory_metrics(case,lat,[[],[],[],[]],.1,deadline)
    assert result['safe']
    assert math.isclose(result['ad_layer_mean_rad'],math.pi/2)
    assert math.isclose(result['ad_sample_mean_rad'],math.pi/2)
