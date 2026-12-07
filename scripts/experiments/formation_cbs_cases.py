"""Deterministic independent formation problems; sampling never consults a team planner."""
import argparse
from collections import deque
import json
from math import ceil, floor, pi
from pathlib import Path

import numpy as np

from formation.bary_prune.curve_lattice import build_lattice

BOUNDS = [0., 12., 0., 9.]
SPACING = .5
LINE_RADIUS = .20
DENSITIES = (('low', .025), ('medium', .055), ('high', .09))
DEFAULT_OUT = Path('results/formation_cbs_comparison')
SEED = 20261207


def map_geometry(index, draw=0):
    rng = np.random.default_rng([SEED, index, draw])
    label, target = DENSITIES[index // 10]
    circles, boxes, occupied = [], [], []
    area = 0.
    world_area = BOUNDS[1]*BOUNDS[3]
    while area < target * world_area:
        circle = len(occupied) % 2 == 0
        w, h = rng.uniform(.43, .85, 2)
        if circle:
            h = w
        x, y = rng.uniform([w/2,h/2], [BOUNDS[1]-w/2,BOUNDS[3]-h/2])
        rect = (x-w/2,x+w/2,y-h/2,y+h/2)
        # Disjoint bounding boxes make the sum of obstacle areas exact.
        if any(rect[0]<b[1] and rect[1]>b[0] and rect[2]<b[3] and rect[3]>b[2]
               for b in occupied):
            continue
        occupied.append(rect)
        if circle:
            circles.append([x,y,w/2])
            area += pi*(w/2)**2
        else:
            boxes.append(list(rect))
            area += w*h
    return dict(map_id=f'm{index:02}', density=label, map_draw=draw,occupancy=area/world_area,
                bounds=BOUNDS, circles=circles, boxes=boxes, spacing=SPACING)


def line_lattice(case):
    return build_lattice(case['bounds'],case['circles'],case['boxes'],case['spacing'],1.,
                         LINE_RADIUS,polyline=True)


def reverse_reach(lat, goal, cache):
    if goal not in cache:
        seen = {goal}
        queue = deque([goal])
        while queue:
            for pid in lat.incoming[queue.popleft()]:
                v = lat.primitives[pid].start
                if v not in seen:
                    seen.add(v)
                    queue.append(v)
        cache[goal] = seen
    return cache[goal]


def node_ids(lat, poses, line):
    return [lat.node(x,y,0 if line else round(yaw/(pi/2)) % 4) for x,y,yaw in poses]


def one_query(geom, index, n, family, lat, ack, caches):
    rng = np.random.default_rng([SEED,index,n,family])
    offsets = np.array([(x + family*.5*(y%2),y) for y in range(n//2) for x in (0,1)])
    if (index+family) % 2:
        offsets = offsets[:,::-1]
    template = offsets - offsets.mean(axis=0)
    lo = np.array([1,1])
    hi = np.array([floor(BOUNDS[1]/SPACING)-1,floor(BOUNDS[3]/SPACING)-1])-np.ceil(offsets.max(axis=0)/SPACING).astype(int)
    for attempt in range(1,20001):
        a, b = rng.integers(lo,hi+1,(2,2))*SPACING
        d = b-a
        if not 4. <= np.linalg.norm(d) <= 7.:
            continue
        axis = int(np.argmax(abs(d)))
        heading = (axis + (2 if d[axis] < 0 else 0))*pi/2
        starts = [[*p,heading] for p in offsets+a]
        goals = [[*p,heading] for p in offsets+b]
        try:
            for grid, line, cache in ((lat,True,caches[0]),(ack,False,caches[1])):
                ss = node_ids(grid,starts,line)
                gg = node_ids(grid,goals,line)
                if any(s not in reverse_reach(grid,g,cache) for s,g in zip(ss,gg)):
                    break
            else:
                return dict(**geom,id=f'm{index:02}_n{n}_q{family}',n=n,family=family,
                            attempts=attempt,template=template.tolist(),starts=starts,goals=goals)
        except KeyError:
            continue
    raise RuntimeError(f'No individually reachable endpoints for {index=} {n=} {family=}')


def generate(out):
    from formation.bary_prune.ack_model import build_ack_lattice
    rows, rejected = [], []
    out.mkdir(parents=True,exist_ok=True)
    for i in range(30):
        for draw in range(1000):
            geo = map_geometry(i,draw)
            lat = line_lattice(geo)
            ack = build_ack_lattice(geo, float('inf'))
            caches = ({},{})
            try:
                block = [one_query(geo,i,n,family,lat,ack,caches)
                         for n in (4,6,8) for family in (0,1)]
            except RuntimeError as e:
                rejected.append(dict(map_id=geo['map_id'],draw=draw,reason=str(e)))
                continue
            rows.extend(block)
            print(geo['map_id'],geo['density'],'draw',draw,'accepted',flush=True)
            break
        else:
            raise RuntimeError(f'No usable map at index {i}')
    (out/'rejected_endpoint_draws.json').write_text(json.dumps(rejected,indent=2)+'\n')
    (out/'cases.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DEFAULT_OUT)
    generate(p.parse_args().out)
