"""Exact identities for the continuous-width proof. Run with Python + SymPy."""
from itertools import product
import sympy as sp


def zero(expression):
    result = sp.factor(expression)
    if result != 0:
        raise ArithmeticError(result)


def main():
    a, d, h, r, k, rho, x = sp.symbols('a d h r K rho x', positive=True)
    # Eliminate squared tangential distance using (r_hat + a)^2.
    tangent_sq = (r+a)**2-(h+a)**2
    zero((h-d)**2+tangent_sq-r**2-(d**2-2*(d+a)*h+2*a*r))
    zero(sp.diff(k*(sp.log(rho/x)+x/rho-1),x)+k*(1/x-1/rho))
    lam, alpha = sp.symbols('lambda alpha', real=True)
    zero((lam-alpha)**2-(lam**2-1)*(1-alpha**2)-(lam*alpha-1)**2)
    ratio_sq=(1-alpha**2)/(lam-alpha)**2
    zero(sp.diff(ratio_sq,alpha)-2*(1-lam*alpha)/(lam-alpha)**3)
    zero(ratio_sq.subs(alpha,1/lam)-1/(lam**2-1))
    w, v, gamma, H = sp.symbols('w v gamma H', real=True)
    for i,j in product((0,1), repeat=2):
        plus,minus=i*(w+gamma*v),j*(w-gamma*v)
        potential=H*(plus**2+minus**2)/2
        R,Z=H*(plus+minus),gamma*H*(plus-minus)
        zero(sp.diff(potential,w)-R)
        zero(sp.diff(potential,v)-Z)
        zero(w*R+v*Z-2*potential)
        zero((gamma*R)**2-Z**2-4*gamma**2*H**2*plus*minus)
    # N-mode work on approaching branches, including the zero-tangent limit.
    speed, D, s = sp.symbols('speed D s',positive=True)
    for sign in (-1,1):
        zero(-s*D*s*(1+sign*v/speed)+v*sign*D*s**2/speed+D*s**2)
    time=sp.Symbol('time')
    distance=sp.Function('d')(time)
    normal=sp.diff(distance,time)
    zero(-distance*sp.diff(normal,time)+sp.diff(distance*normal,time)-normal**2)
    print('24 exact identities verified with SymPy',sp.__version__)


if __name__=='__main__':
    main()
