"""Numerical examples for fast Nakagami fading. Python 3 + NumPy.

Run python3 scripts/nakagami.py from twc/. No simulation or external input is required.
The delay calculation uses the continuous count in (35), H=3 m, beta=4.
The last test uses the integer count at the coverage distance in Fig. 3(b).
"""
import math
import numpy as np

GATE = .01
R = 3*math.sqrt(3.)
BITS = 1000
COUNT = 7
EPS = .01
SHAPES = (1, 2, 4, 8)
NOISE = (-20, -50, -100)


def series(t, power, j, terms=112):
    """For N(u)=u**(-power), evaluate the log penalty (j=0) from above,
    and the jth coefficient of the logarithm of the pgf from below (j>0).
    Expand about y=t/(1+t) using 1+tu=(1+t)(1-y(1-u)).
    Every term is nonnegative. At j=0 the term ratio is at most y.
    """
    y = t/(1+t)
    assert np.all((0 <= y) & (y <= 2/3))
    if j == 0:
        term = y/(1-power)
    else:
        term = (1-y)*y**j/(j-power)
    total = term.copy()
    for n in range(terms-1):
        ratio = (n+1)/(n+2-power) if j == 0 else (n+j+1)/(n+j+1-power)
        term = term*(ratio*y)
        total += term
    if j == 0:
        total += term*y/(1-y)
    return total


def integrals(t):
    # At r=3 sqrt(3), N(r,u)=(2r/3)u^(-1/4)+(r^2/9)u^(-1/2).
    return [(2*R/3)*series(t,.25,j)+(R*R/9)*series(t,.5,j)
            for j in range(max(SHAPES))]


def survival(t, parts, db, k):
    """Return the one-term and full spatial lower bounds."""
    noise = t*10**(db/10)*R**4
    p = [np.exp(-k*(noise+parts[0]))]
    for n in range(1, k):
        p.append(k*sum(j*(parts[j]+(noise if j==1 else 0))*p[n-j]
                       for j in range(1, n+1))/n)
    return p[0], sum(p)


def span(t, b):
    """Right endpoints give a lower sum for the service-transform gain.

    Include the jump at the gate and discard the positive tail beyond t=2.
    Any positive value of the tilt gives a sufficient span. The numerical
    search is used to choose one and need not locate a global optimum.
    """
    assert np.all(np.diff(b) <= 2.e-13) and np.all(b >= 0)
    # Downward allowance for rounding, not formal interval arithmetic.
    masses = np.r_[b[:-1]-b[1:], b[-1]]
    logs = np.log1p(t)
    def objective(x):
        a = math.exp(x)
        gain = (1-1.e-11)*np.sum(masses*(-np.expm1(-a*logs)))
        return (a*BITS*math.log(2)+math.log(COUNT/EPS)) / (-math.log1p(-gain))
    left, right = -12., 10.
    c = (math.sqrt(5)-1)/2
    x, y = right-c*(right-left), left+c*(right-left)
    fx, fy = objective(x), objective(y)
    for _ in range(54):
        if fx <= fy:
            right, y, fy = y, x, fx
            x = right-c*(right-left)
            fx = objective(x)
        else:
            left, x, fx = x, y, fy
            y = left+c*(right-left)
            fy = objective(y)
    x = x if fx < fy else y
    return objective(x), math.exp(x)*math.log(2)


def independent_check():
    """Integrate after u=x^4 and compare with the positive series."""
    t = np.geomspace(.01, 2., 41)
    x,w = np.polynomial.legendre.leggauss(80)
    x = (1+x[:, None])/2
    u = x**4
    weights = w[:, None]*2*((2*R/3)*x**2+(R*R/9)*x)
    parts = integrals(t)
    for j in range(max(SHAPES)):
        q = t/(1+t*u)
        kernel = q if j == 0 else q**j*u**(j-1)/(1+t*u)
        np.testing.assert_allclose(parts[j], np.sum(weights*kernel,axis=0),
                                   rtol=2.e-12, atol=1.e-24)
    # Closed-form k=2 expression from the first derivative.
    for db in NOISE:
        x0 = 10**(db/10)*R**4
        expected = np.exp(-2*(x0*t+parts[0]))*(1+2*(x0*t+parts[1]))
        np.testing.assert_allclose(survival(t,parts,db,2)[1],expected,rtol=1.e-13)


def boundary():
    """Mean normalized denominator at tau_0 for both count bounds."""
    def continuous(r):
        return 1.e-5*r**4 + 8*r/9+2*r*r/9-max(0.,r*r/9-2*r/3)
    lo, hi = 6., 40.
    for _ in range(70):
        mid = (lo+hi)/2
        if continuous(mid) <= 1/GATE:
            lo = mid
        else:
            hi = mid
    r = (lo+hi)/2
    # Invert N(r,u)>=j. The tail weight is decreasing in j.
    n = 1_000_000
    c = r*r/9-2*r/3
    w = np.minimum(1., (r/(3*(np.sqrt(1+c+np.arange(1,n+1))-1)))**4)
    partial = 1.e-5*r**4+w.sum()
    def tail(x):
        v = math.sqrt(1+c+x)-1
        return (r/3)**4*(v**(-2)+(2/3)*v**(-3))
    lower = partial+tail(n+1)
    upper = partial+tail(n)
    assert 99.50051802 < lower < upper < 99.50051803 and math.isclose(continuous(r),100)
    print(f'tau0={r:.10f}, continuous mean={continuous(r):.9f}, '
          'integer mean between 99.50051802 and 99.50051803')


def run(intervals):
    t = np.geomspace(GATE, 2., intervals+1)
    parts = integrals(t)
    result = {}
    print(f'{intervals} intervals, m={BITS}, risk={EPS}, count={COUNT}')
    print('dB   k     b^k(gate)      full(gate)    T(one term)  T(full)   theta(full)')
    for db in NOISE:
        for k in SHAPES:
            base, full = survival(t,parts,db,k)
            assert np.all(base <= full)
            tm, _ = span(t,base)
            tn, theta = span(t,full)
            result[db,k] = (tm,tn)
            print(f'{db:3} {k:3}  {base[0]:13.10f} {full[0]:14.10f}'
                  f' {math.ceil(tm):13d} {math.ceil(tn):9d}  {theta:.9f}')
    return result


if __name__ == '__main__':
    independent_check()
    boundary()
    coarse = run(8192)
    fine = run(32768)
    for key in fine:
        assert np.all(np.asarray(fine[key]) <= np.asarray(coarse[key])+1.e-7)
        assert np.all(np.asarray(coarse[key])/np.asarray(fine[key]) < 1.001)
