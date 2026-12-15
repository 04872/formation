"""Search for violations of Proposition 1 under ideal feedback, with tight replays."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from random import Random

import numpy as np

from ..dissipative_nav import simulate
from ..dissipative_nav.cases import Case, circle
from .benchmark import OUT, geometry, summarize, write_csv
from .cases import CFG, pinch
from .controller import WidthRun, FIELDS


class AuditRun(WidthRun):
    def arrived(self, state):
        # A goal tolerance ball may intersect the active band. Observe the exit.
        if self.lock is not None:
            return -1.
        return super().arrived(state)


def challenges():
    # Approach a narrowing corridor from both sides, including zero tangent speed.
    rng = Random(12015)
    for i in range(48):
        gap = 10**rng.uniform(-1.55, -.25)
        side = rng.choice((-1, 1))
        c = pinch(f'wall_{i}', gap, rng.uniform(.2, .5), rng.uniform(-1.5, -1.), side)
        x, y = c.initial[:2]
        vx = rng.choice((0., .65, -.65))
        vy = -side*rng.choice((0., .15, 1.65))
        yield replace(c, initial=(x, y, vx, vy))
    # Exact equality 3d=s at entry. Two equal competitors, mirrored about y=0.
    for i, (d, vx, vy) in enumerate(product((.125, .1875, .25), (-1., 0., 1.), (-1., 0., 1.))):
        radius = .55
        offset = radius + 3*d
        bodies = (circle(0, 0, .6), circle(-1-d-.6*offset, .8*offset, .15),
                  circle(-1-d-.6*offset, -.8*offset, .15))
        yield Case(f'tie_{i}', bodies, (-1-d, 0., vx, vy), (2., 0.))
    # Nominal approach from rest at an axial alignment, goal close to the body.
    for i, (clearance, vy) in enumerate(product((.001, .01, .05, .3), (0., 1e-6, -1e-6))):
        yield Case(f'goal_{i}', (circle(0., 0., .6),), (-3., 0., 0., vy), (1+clearance, 0.))


def check(job):
    case, fine = job
    geometry(case)
    # Evaluate inside the singular domain. No clipping of controller distances.
    simulate.RESOLUTION = 1e-11 if fine else 1e-7
    cfg = replace(CFG, horizon=180. if fine else 45.)
    run = AuditRun(case, cfg, 'continuous')
    run.ideal(max_step=.025 if fine else .08, rtol=2e-9 if fine else 2e-7)
    a = np.asarray(run.trace)
    row, visits = summarize('challenge', run, 'fine' if fine else 'ideal', a)
    data = dict(zip(FIELDS, a.T))
    row.update(min_outer=min((v['min_outer'] for v in visits), default=None),
               min_nu=min((v['min_nu'] for v in visits), default=None),
               turns=max((v['turns'] for v in visits), default=None),
               entry_time=visits[0]['enter_s'] if visits else None,
               terminal_speed=np.hypot(*a[-1,3:5]),
               terminal_lock=data['lock'][-1],
               terminal_w=data['wx'][-1],
               terminal_nu=data['nu'][-1])
    row['violation'] = bool(row['min_d'] <= 0 or row['q_violated'] or
        len(visits)>row['count_bound'] or any(
            v['min_outer']<=0 or v['min_nu'] < -1e-8 or v['turns']>1+1e-8 or
            v['speed_excess']>1e-8 or ('exit_s' in v and
            min(v['energy_slack'],v['exit_geom']) < -1e-8) for v in visits))
    return row


if __name__ == '__main__':
    target = OUT/'audit'/'guarded'
    target.mkdir(parents=True, exist_ok=True)
    cases = list(challenges())
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(check, [(c, False) for c in cases]))
        write_csv(target/'initial.csv',rows)
        jobs = [(c, True) for c,r in zip(cases,rows) if r['status']!='arrived' or r['violation']]
        rows.extend(pool.map(check, jobs))
    write_csv(target/'search.csv',rows)
