"""Check the published measurements against the raw trajectory archives."""
import argparse
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from shapely.geometry import Point, Polygon

from .cases import Config, geometry_audit, maps
from .report import EVIDENCE


def audit(dest):
    cfg=Config()
    cases={c.name:c for c in maps()}
    metrics=pd.read_csv(dest/'metrics.csv')
    episodes=pd.read_csv(dest/'episodes.csv')
    shapes={name:[Polygon(b.outline(0.,n=2400)) for b in c.bodies] for name,c in cases.items()}
    max_oracle_error=0.
    checks=0
    runs=0
    main=metrics[metrics.regime.isin(['ideal','sample5'])]
    assert len(main.groupby(['case','method','regime']))==len(cases)*6*2==len(main)
    for c in cases.values():
        geometry_audit(c,cfg)
    for regime,group in metrics.groupby('regime'):
        with ZipFile(dest/f'traces_{regime}.zip') as z:
            columns=z.read('columns.txt').decode().splitlines()
            for r in group.itertuples():
                a=np.load(BytesIO(z.read(f'{r.case}__{r.method}.npy')))
                col=dict(zip(columns,a.T))
                t=col['time']
                c=cases[r.case]
                goal_d=np.hypot(col['x']-c.goal[0],col['y']-c.goal[1])
                speed=np.hypot(col['vx'],col['vy'])
                energy=.5*(cfg.kp*goal_d**2+cfg.mass*speed**2)
                np.testing.assert_allclose(energy,col['energy'],rtol=1e-12,atol=1e-12)
                assert np.all(np.diff(t)>=-1e-12) and abs(t[-1]-r.end_s)<1e-9
                assert abs(min(col['nearest_d'])-r.min_d_m)<1e-9
                assert bool(r.safe_arrival)==bool(goal_d[-1]<=cfg.pos_tol+1e-9 and
                           speed[-1]<=cfg.vel_tol+1e-9 and min(col['nearest_d'])>0)
                # Independent geometric audit: distance to an inscribed polygon
                # of each physical body minus the disk inflation, at spaced states.
                for i in np.unique(np.linspace(0,len(t)-1,17,dtype=int).tolist()+
                                   [int(np.argmin(col['nearest_d']))]):
                    point=Point(col['x'][i],col['y'][i])
                    d=min(poly.distance(point) for poly in shapes[c.name])-cfg.a
                    max_oracle_error=max(max_oracle_error,abs(d-col['nearest_d'][i]))
                    checks+=1
                if regime=='ideal' and r.method in ('full','minimal','fixed'):
                    assert r.active_count==r.completed<=r.count_bound
                    for e in episodes.query('case==@r.case and method==@r.method and regime==@regime').itertuples():
                        use=(t>=e.enter_s)&(t<=e.exit_s)&(col['lock']==e.index)
                        assert np.all(col['sigma'][use]==e.sigma)
                        assert e.entry_support<=1e-8 and e.entry_d<=cfg.rho/2+1e-8
                        assert e.entry_speed<=e.va+1e-8 and e.exit_support>=cfg.rho/2-1e-8
                        assert e.Vout<=e.Uin-e.B/4+1e-8 and e.energy_slack>=-1e-8
                        assert min(col['locked_d'][use])>0 and max(col['locked_d'][use])<cfg.rho
                        assert max(speed[use])<=e.va+1e-8 and min(col['nu'][use])>=-1e-8
                        assert e.local_B_slack>=-1e-8 and e.nu_floor_slack>=-1e-8
                        assert e.duration_s<e.circ_upper_s
                if regime.startswith('sample') or regime=='ideal_cap':
                    assert max(np.hypot(col['fx'],col['fy']))<=cfg.mass*cfg.brake+1e-9
                runs+=1
    assert max_oracle_error<2e-5
    failed=main.query("regime=='sample5' and not safe_arrival")
    for comparison in ('sample1','ideal_cap'):
        assert len(failed.merge(metrics[metrics.regime==comparison],on=['case','method']))==len(failed)
    return dict(trajectories=runs,paired_main=len(main),geometry_checks=checks,
                max_polygon_distance_difference_m=max_oracle_error,
                eligible_sampled_failures=len(failed),ideal_full_episodes=len(
                    episodes.query("regime=='ideal' and method=='full'")))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence',type=Path,default=EVIDENCE)
    args=p.parse_args()
    print(json.dumps(audit(args.evidence),indent=2))
