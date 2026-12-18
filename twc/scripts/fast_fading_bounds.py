"""Sufficient spans in Fig. 4 for independent unit-mean exponential powers.

The four links end at o and start at (±3,0) and (0,±3√3), in distance
order. Each message contains m bits. A use below ETA0 earns zero bits.
Run python3 scripts/fast_fading_bounds.py from twc/ for numerical
checks. All ratios passed to spans() are linear.
"""
import math
import numpy as np

ETA0 = 0.01
LOSSES = (1/81, 1/81, 1/729, 1/729)
RADIUS = 3*math.sqrt(3)
COUNT = math.floor((1+RADIUS/3)**2)


def _tails(gamma0):
    """Noise exponent and residual power ratios. None selects (35)."""
    for i, loss in enumerate(LOSSES):
        yield gamma0/loss, tuple(x/loss for x in LOSSES[i+1:])
    yield gamma0/LOSSES[-1], None


def log_penalty(t, r=RADIUS):
    """Logarithmic interference bound in (35), beta=4 and H=3 m.

    At r >= r0 = 1, the r endpoint dominates 0 for these parameters.
    Use u=x^4 for the two integrals of t*u^(-k/4)/(1+t*u), k=1,2.
    The first is 4*a*integral_0^a y^2/(1+y^4) dy with a=t^(1/4).
    atan2 follows its continuous branch through t=1. The last term
    subtracts the ball/ring count difference when r exceeds 2H.
    """
    t = np.asarray(t, dtype=float)
    if r < 1 or np.any(t < 0):
        raise ValueError('This formula requires r >= 1 and t >= 0.')
    root = np.sqrt(t)
    a = np.sqrt(root)
    w = np.sqrt(2.)*a
    j1 = (a/np.sqrt(2.))*(np.log1p(-2*w/(1+root+w))
                            + 2*np.arctan2(w, 1-root))
    j2 = 2*root*np.arctan(root)
    return (2*r/3)*j1 + (r*r/9)*j2 - max(r*r/9-2*r/3, 0.)*np.log1p(t)


def _transform(c, b, intervals, *, check=False):
    """Return a function of a=theta/ln(2) giving -ln E[2^(-a R)].

    With g(t)=1-(1+t)^(-a), 1-E[2^(-a R)] equals
    g(ETA0) S(ETA0) + integral from ETA0 to infinity of g'(t) S(t).
    The integrand has nonnegative fourth derivative: its factors are
    completely monotone. In (35) the penalty has alternating derivatives
    starting with a positive first derivative. The two-node Gauss rule
    therefore underestimates the integral. Discarding the positive
    remainder beyond the cutoff also gives a conservative exponent.
    The check uses Simpson's rule (opposite sign of error) and adds an
    upper bound on the omitted integral. The quadrature directions hold
    in exact arithmetic. Floating-point results are checked separately.
    """
    def survival(t):
        if b is None:
            return np.exp(-c*t-log_penalty(t))
        s = np.exp(-c*t)
        for ratio in b:
            s = s/(1+ratio*t)
        return s

    end = ETA0 + 42/c
    edges = np.geomspace(ETA0, end, intervals+1)
    mid = (edges[:-1]+edges[1:])/2
    width = np.diff(edges)
    if check:
        nodes = np.array([edges[:-1], mid, edges[1:]])
        weights = width*np.array([[1.], [4.], [1.]])/6
    else:
        half = width/(2*math.sqrt(3))
        nodes = np.array([mid-half, mid+half])
        weights = width/2
    weighted = (weights*survival(nodes)/(1+nodes)).ravel()
    logs = np.log1p(nodes).ravel()
    gate = float(survival(ETA0))

    def exponent(a):
        gain = -math.expm1(-a*math.log1p(ETA0))*gate
        gain += a*float(np.sum(weighted*np.exp(-a*logs)))
        if check:
            gain += math.exp(-c*end-a*math.log1p(end))
        else:
            # Leave a small margin for floating-point evaluation.
            gain *= 1-1.e-12
        return -math.log1p(-gain)
    return exponent


def _span(exponent, m, risk):
    """Search over log(a) by golden section. Each trial is sufficient."""
    def objective(x):
        a = math.exp(x)
        return (a*m*math.log(2)-math.log(risk))/exponent(a)

    left, right = math.log(1.e-6), math.log(1.e4)
    p = (math.sqrt(5)-1)/2
    x, y = right-p*(right-left), left+p*(right-left)
    fx, fy = objective(x), objective(y)
    for _ in range(60):
        if fx <= fy:
            right, y, fy = y, x, fx
            x = right-p*(right-left)
            fx = objective(x)
        else:
            left, x, fx = x, y, fy
            y = left+p*(right-left)
            fy = objective(y)
    return (fx, math.exp(x)) if fx <= fy else (fy, math.exp(y))


def spans(gamma0, m, epsilon=0.01):
    """Return integer spans for known geometry and spatial regulation.

    Allocate epsilon/4 to each of the four SIC steps. For the spatial
    bound, allocate epsilon/7 uniformly to every link within RADIUS.
    Both calculations use the union bound across messages.
    """
    if not (math.isfinite(gamma0) and gamma0 > 0 and
            math.isfinite(m) and m > 0 and 0 < epsilon < 1):
        raise ValueError('Require positive noise and message size, and 0 < epsilon < 1.')
    times = []
    for (c, b), count in zip(_tails(gamma0), [len(LOSSES)]*len(LOSSES)+[COUNT]):
        t, _ = _span(_transform(c, b, 1024), m, epsilon/count)
        times.append(math.ceil(t))
    return max(times[:-1]), times[-1]


def cdf_bounds(gamma0, m, deadlines, intervals=1024, check=False):
    """Lower bounds on P(max d_i <= T) using the same risks as spans().

    For each rank use a grid of admissible tilts plus the one minimizing
    its 99% sufficient span. Four times the largest individual failure
    bound permits exactly the same risk allocation as the span plot.
    The second calculation treats up to COUNT steps. Keep negative
    lower bounds in the CSV, as produced by the union bound.
    """
    logs = []
    for i, (c, b) in enumerate(_tails(gamma0)):
        exponent = _transform(c, b, intervals, check=check)
        _, optimum = _span(_transform(c, b, 1024), m, .01/(4 if i < 4 else COUNT))
        a = np.r_[0., np.geomspace(1.e-5, 1.e3, 601), optimum]
        zeta = np.array([0.] + [exponent(t) for t in a[1:]])
        logs.append((a*m*math.log(2)-deadlines[:,None]*zeta).min(axis=1))
    return (1-4*np.exp(np.max(logs[:-1],axis=0)), 1-COUNT*np.exp(logs[-1]))


def self_check():
    """Refine the mesh and compare with the opposite quadrature bound."""
    from generate_bounds import PARAMETERS, eta
    assert COUNT == 7
    drift = bracket = 0.
    for gamma in (.1, .001, .00001):
        tails = list(_tails(gamma))
        # Proposition 17 with q(t)=exp(-t), for comparison with Corollary 18.
        linear = 1/eta(RADIUS, dict(PARAMETERS, gamma0=gamma))
        baseline = _transform(linear, (), 1024)
        for bits in (10, 20, 50, 100, 200, 500, 1000):
            times = []
            for i, (c, b) in enumerate(tails):
                risk = .01/(4 if i < 4 else 7)
                base = _transform(c, b, 1024)
                fine = _transform(c, b, 2048)
                upper = _transform(c, b, 2048, check=True)
                t, a = _span(base, bits, risk)
                refined, _ = _span(fine, bits, risk)
                alternate, _ = _span(upper, bits, risk)
                assert 0 < base(a) <= upper(a)
                assert a*bits*math.log(2) - math.ceil(t)*base(a) <= math.log(risk)
                drift = max(drift, abs(t-refined))
                bracket = max(bracket, abs(t-alternate))
                assert math.ceil(t) == math.ceil(refined) == math.ceil(alternate)
                times.append(math.ceil(t))
            result = spans(gamma, bits)
            assert result == (max(times[:-1]), times[-1])
            old = math.ceil(_span(baseline, bits, .01/COUNT)[0])
            assert result[0] <= result[1] <= old
            print(f'gamma0={gamma:g}  m={bits:4d}  known={result[0]:6d}  '
                  f'spatial={result[1]:6d}  linear={old:6d}')
    print(f'Maximum span changes in channel uses: mesh doubling {drift:.3g}, '
          f'opposite rule {bracket:.3g}. All integer spans agree.')


if __name__ == '__main__':
    self_check()
