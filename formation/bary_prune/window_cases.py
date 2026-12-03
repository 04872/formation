"""Explicit two-layer affine-inconsistency examples on five independent graphs.

The fast graph has two three-hop tracks per robot.  Track A uses harmonic
amplitudes (.85, 1.05) and B uses (1.05, .85).  Distinct copies add a tiny
vertical displacement, and are connected only within their own track.  The
optional four-hop track is an independent, nominal affine formation route.
"""
from __future__ import annotations

import numpy as np

from .cases import Case, _add_edge


def pentagon_case(copies: int = 1, escape: bool = False) -> Case:
    """Return a five-robot case with a three-hop lower bound.

    At each fast layer some five-robot configuration fits within epsilon, but
    no choice of complete fast tracks does.  For the two layers together,
    the second-harmonic dual witness gives 9.5 versus 10*epsilon=9, before
    the small copy offsets.  The nominal bypass, when requested, takes four
    hops and gives an explicit zero-error solution.
    """
    if isinstance(copies, bool) or not isinstance(copies, (int, np.integer)) or copies < 1:
        raise ValueError('copies must be a positive integer')
    theta = 2 * np.pi * np.arange(5) / 5
    template = 10 * np.column_stack((np.cos(theta), np.sin(theta)))
    harmonic = np.column_stack((np.cos(2 * theta), np.sin(2 * theta)))
    points, neighbors = [], []
    # All offsets lie in a fixed interval, independently of copy count.
    offsets = 1.e-4 * (np.arange(copies) + 1) / (copies + 1)
    for i in range(5):
        r, e = template[i], harmonic[i]
        nodes = [r.copy(), r + [300., 0.]]
        adj = [[], []]
        for alpha, beta in ((.85, 1.05), (1.05, .85)):
            first, second = [], []
            for offset in offsets:
                first.append(len(nodes)); nodes.append(r + [100., offset] + alpha * e); adj.append([])
                second.append(len(nodes)); nodes.append(r + [200., offset] + beta * e); adj.append([])
            for a in first:
                _add_edge(adj, 0, a)
                for b in second:
                    _add_edge(adj, a, b)
            for b in second:
                _add_edge(adj, b, 1)
        if escape:
            bypass = []
            for x, y in ((75., 20.), (150., 20.), (225., 20.)):
                bypass.append(len(nodes)); nodes.append(r + [x, y]); adj.append([])
            for a, b in zip([0] + bypass, bypass + [1]):
                _add_edge(adj, a, b)
        points.append(np.asarray(nodes))
        neighbors.append(tuple(np.asarray(row, dtype=int) for row in adj))
    xy = np.vstack(points)
    bounds = (float(xy[:, 0].min()-1), float(xy[:, 0].max()+1),
              float(xy[:, 1].min()-1), float(xy[:, 1].max()+1))
    return Case(name=f'pentagon_window_m{copies}_escape{int(escape)}', template=template,
                points=tuple(points), neighbors=tuple(neighbors), start=(0,)*5, goal=(1,)*5,
                obstacles=np.empty((0, 3)), bounds=bounds, radius=.1, epsilon=.9, dt=1.,
                metadata={'family':'pentagon_two_layer_window', 'copies':int(copies),
                          'fast_hops':3, 'escape_hops':4 if escape else None,
                          'copy_offset_max':1.e-4, 'fast_amplitudes':((.85,1.05),(1.05,.85)),
                          'wait_edges':'caller adds self transitions'})
