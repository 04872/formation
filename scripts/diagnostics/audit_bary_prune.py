"""Independent continuous-edge and affine checks for the reported synchronous solutions."""
import numpy as np
from scipy.optimize import minimize
from itertools import combinations


def minimum_distance(relative_start, relative_end):
    delta=relative_end-relative_start
    s=max(0.,min(1.,-np.dot(delta,relative_start)/max(np.dot(delta,delta),1.e-25)))
    return np.linalg.norm(relative_start+s*delta)


def check_solution(case, path, epsilon):
    if tuple(path[0])!=case.start or tuple(path[-1])!=case.goal:
        raise ValueError('incorrect terminals')
    template=np.column_stack([np.ones(len(case.start)),case.template])
    xy=np.stack([[case.points[i][v] for i,v in enumerate(state)] for state in path])
    min_pair=min_obs=float('inf')
    worst_fit=0.
    # Independent primal witnesses: solve only when least squares misses the error disks.
    for p in xy:
        beta=np.linalg.lstsq(template,p,rcond=None)[0]
        def errors(b):
            return np.sum((template@b.reshape(3,2)-p)**2,axis=1)
        max_err=np.sqrt(max(errors(beta)))
        if max_err>epsilon+1.e-9:
            def inequalities(x):
                return x[-1]-errors(x[:-1])
            sol=minimize(lambda x:x[-1],np.r_[beta.ravel(),max_err**2],
                         constraints=[dict(type='ineq',fun=inequalities)],
                         method='SLSQP',options={'ftol':1.e-12,'maxiter':200})
            max_err=np.sqrt(max(errors(sol.x[:-1])))
        worst_fit=max(worst_fit,max_err)
    for k,(u,v) in enumerate(zip(path,path[1:])):
        for i,(a,b) in enumerate(zip(u,v)):
            if a!=b and b not in case.neighbors[i][a]:
                raise ValueError('not a roadmap edge')
            for x,y,r in case.obstacles:
                o=np.array([x,y])
                min_obs=min(min_obs, minimum_distance(xy[k,i]-o,xy[k+1,i]-o)-r-case.radius)
        for i,j in combinations(range(len(u)),2):
            min_pair=min(min_pair, minimum_distance(xy[k,i]-xy[k,j],xy[k+1,i]-xy[k+1,j])-2*case.radius)
    if min(min_obs,min_pair)<-1.e-8 or worst_fit>epsilon+1.e-7:
        raise ValueError((case.name,min_obs,min_pair,worst_fit,epsilon))
    return dict(min_obstacle_margin=None if np.isinf(min_obs) else float(min_obs),
                min_body_margin=float(min_pair), certified_pose_fit_upper=float(worst_fit))
