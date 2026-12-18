"""Sufficient spans in Fig. 4 for independent unit-mean Gamma(k,k) powers, k=1,2.

The four links end at o and start at (±3,0) and (0,±3√3), in distance
order. Each message contains m bits. A use below ETA0 earns zero bits.
Run python3 scripts/fast_fading_bounds.py from twc/ for numerical
checks. All ratios passed to spans() are linear.
"""
import math
import numpy as np

ETA0 = 0.01
INTERVALS = 4096
LOSSES = (1/81, 1/81, 1/729, 1/729)
RADIUS = 3*math.sqrt(3)
COUNT = math.floor((1+RADIUS/3)**2)


def _tails(gamma0):
    """Noise exponent and residual power ratios. None selects (35)."""
    for i, loss in enumerate(LOSSES):
        yield gamma0/loss, tuple(x/loss for x in LOSSES[i+1:])
    yield gamma0/LOSSES[-1], None


def _limiting_steps(gamma0):
    """Only the earliest step at each distance can maximize the failure bound.

    At equal target loss the later step has the same desired-power law
    and a subset of the interferers. Coupling the two desired powers
    gives ordered service at every tilt. Keep all four terms in the
    union factor. This also avoids subtractive cancellation when the
    final, interference-free link has a very small service transform.
    """
    for i, (c, b) in enumerate(_tails(gamma0)):
        if b is None:
            yield c, b, COUNT
        elif i == 0 or LOSSES[i] != LOSSES[i-1]:
            yield c, b, len(LOSSES)


def log_penalty(t, r=RADIUS, derivative=False):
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
    if derivative:
        # J_p=t^p integral_0^t x^(-p)/(1+x) dx, p=1/4 or 1/2.
        # J_p'=p J_p/t + 1/(1+t), with J_p'(0)=1/(1-p).
        j1 = .25*np.divide(j1,t,out=np.full_like(t,4/3),where=t>0) + 1/(1+t)
        j2 = .50*np.divide(j2,t,out=np.full_like(t,2.),where=t>0) + 1/(1+t)
        correction = 1/(1+t)
    else:
        correction = np.log1p(t)
    return (2*r/3)*j1 + (r*r/9)*j2 - max(r*r/9-2*r/3, 0.)*correction


def _laplace(t, c, b, shape, derivative=False):
    """F(t)=E[exp(-shape*t*Z)] or -F'(t) for a normalized denominator Z.

    b contains residual relative path losses. With b=None use the
    dominating denominator in (40). Here r<2H and N(r,u)>=N(0,u).
    """
    if b is None:
        f = np.exp(-shape*(c*t+log_penalty(t)))
        return shape*(c+log_penalty(t,derivative=True))*f if derivative else f
    f = np.exp(-shape*c*t)
    slope = c
    for ratio in b:
        f = f/(1+ratio*t)**shape
        if derivative:
            slope = slope + ratio/(1+ratio*t)
    return shape*slope*f if derivative else f


def survival(t, c, b, shape):
    """The full gamma survival probability, or its spatial lower bound."""
    if shape not in (1, 2):
        raise ValueError('This figure uses shape 1 or 2.')
    f = _laplace(t,c,b,shape)
    if shape == 2:
        f = f + t*_laplace(t,c,b,shape,derivative=True)
    return f


def _rule(edges, check):
    mid = (edges[:-1]+edges[1:])/2
    width = np.diff(edges)
    if check:
        return np.array([edges[:-1], mid, edges[1:]]), width*np.array([[1.], [4.], [1.]])/6
    half = width/(2*math.sqrt(3))
    return np.array([mid-half, mid+half]), width/2


def _transform(c, b, intervals, *, check=False, shape=1):
    """Return a function of a=theta/ln(2) giving -ln E[2^(-a R)].

    For g(t)=1-(1+t)^(-a) and survival S, the gain in (32) is
    g(ETA0) S(ETA0) + integral from ETA0 to infinity of g'(t) S(t).
    With shape 2, integrate F and -tF' separately. Use u=t^2 in
    the latter integral so the factor t disappears. F and -F' are
    completely monotone, as are products with (1+t)^(-a-1) and
    their compositions with sqrt(u). Each fourth derivative is thus
    nonnegative. Two-point Gauss underestimates each integral in
    exact arithmetic, while Simpson plus an upper tail bound gives
    a check in the other direction. The gate uses the full survival.
    """
    end = ETA0 + 42/c
    edges = np.geomspace(ETA0, end, intervals+1)
    nodes, weights = _rule(edges, check)
    weighted = (weights*_laplace(nodes,c,b,shape)/(1+nodes)).ravel()
    logs = np.log1p(nodes).ravel()
    if shape == 2:
        u, weights = _rule(edges**2,check)
        nodes = np.sqrt(u)
        second = weights*_laplace(nodes,c,b,shape,derivative=True)/(2*(1+nodes))
        weighted = np.r_[weighted,second.ravel()]
        logs = np.r_[logs,np.log1p(nodes).ravel()]
    gate = float(survival(ETA0,c,b,shape))
    tail = float(survival(end,c,b,shape)) if check else 0.

    def exponent(a):
        gain = -math.expm1(-a*math.log1p(ETA0))*gate
        gain += a*float(np.sum(weighted*np.exp(-a*logs)))
        if check:
            gain += tail*math.exp(-a*math.log1p(end))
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


def spans(gamma0, m, epsilon=0.01, *, shape=1):
    """Return integer spans for known geometry and spatial regulation.

    Allocate epsilon/4 to each of the four SIC steps. For the spatial
    bound, allocate epsilon/7 uniformly to every link within RADIUS.
    Both calculations use the union bound across messages.
    """
    if not (math.isfinite(gamma0) and gamma0 > 0 and
            math.isfinite(m) and m > 0 and 0 < epsilon < 1):
        raise ValueError('Require positive noise and message size, and 0 < epsilon < 1.')
    times = []
    for c, b, count in _limiting_steps(gamma0):
        t, _ = _span(_transform(c, b, INTERVALS, shape=shape), m, epsilon/count)
        times.append(math.ceil(t))
    return max(times[:-1]), times[-1]


def cdf_bounds(gamma0, m, deadlines, intervals=INTERVALS, check=False, *, shape=1):
    """Lower bounds on P(max d_i <= T) using the same risks as spans().

    For each limiting rank use a grid of admissible tilts plus the one minimizing
    its 99% sufficient span. Four times the largest individual failure
    bound permits exactly the same risk allocation as the span plot.
    The second calculation treats up to COUNT steps. Keep negative
    lower bounds in the CSV, as produced by the union bound.
    """
    logs = []
    for c, b, count in _limiting_steps(gamma0):
        exponent = _transform(c, b, intervals, check=check, shape=shape)
        _, optimum = _span(_transform(c, b, INTERVALS, shape=shape), m, .01/count)
        a = np.r_[0., np.geomspace(1.e-5, 1.e3, 601), optimum]
        zeta = np.array([0.] + [exponent(t) for t in a[1:]])
        logs.append((a*m*math.log(2)-deadlines[:,None]*zeta).min(axis=1))
    return (1-4*np.exp(np.max(logs[:-1],axis=0)), 1-COUNT*np.exp(logs[-1]))


def self_check(shape):
    """Refine the mesh and compare with the opposite quadrature bound."""
    from generate_bounds import PARAMETERS, eta
    assert COUNT == 7
    drift = bracket = 0.
    for gamma in (1.e-2, 1.e-5, 1.e-10):
        tails = list(_limiting_steps(gamma))
        # Jensen using the first term exp(-shape*t) only.
        linear = 1/eta(RADIUS, dict(PARAMETERS, gamma0=gamma))
        baseline = _transform(shape*linear, (), INTERVALS)
        for bits in (10, 20, 50, 100, 200, 500, 1000):
            times = []
            for c, b, count in tails:
                risk = .01/count
                base = _transform(c, b, INTERVALS, shape=shape)
                fine = _transform(c, b, 2*INTERVALS, shape=shape)
                upper = _transform(c, b, 2*INTERVALS, check=True, shape=shape)
                t, a = _span(base, bits, risk)
                refined, _ = _span(fine, bits, risk)
                alternate, _ = _span(upper, bits, risk)
                assert 0 < base(a) <= upper(a)
                assert a*bits*math.log(2) - math.ceil(t)*base(a) <= math.log(risk)
                drift = max(drift, abs(t-refined))
                bracket = max(bracket, abs(t-alternate))
                assert math.ceil(t) == math.ceil(refined) == math.ceil(alternate)
                times.append(math.ceil(t))
            result = spans(gamma, bits, shape=shape)
            assert result == (max(times[:-1]), times[-1])
            old = math.ceil(_span(baseline, bits, .01/COUNT)[0])
            assert result[0] <= result[1] <= old
            print(f'k={shape} gamma0={gamma:g}  m={bits:4d}  known={result[0]:6d}  '
                  f'spatial={result[1]:6d}  linear={old:6d}')
    print(f'Maximum span changes in channel uses: mesh doubling {drift:.3g}, '
          f'opposite rule {bracket:.3g}. All integer spans agree.')


if __name__ == '__main__':
    for k in (1, 2):
        self_check(k)
