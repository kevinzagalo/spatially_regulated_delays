"""Numerical checks of the causal cell-free schedule in Section IV-C.

Run with Python 3 and NumPy. Finite arrays exercise the rank construction
and conditional SrIR formulas. Only the analytical proof extends them to
the entire plane. All distances are expressed in units of r0.
"""
import numpy as np


def ball(r, beta, coeff):
    """W(r), the ball bound divided by ell(r)."""
    t = np.maximum(1., r)
    return sum(a * beta / (beta - k) * t**k for k, a in enumerate(coeff))


def tail(r, beta, coeff):
    """Smaller of the ring and ball bounds, divided by ell(r)."""
    _, rho, nu = coeff
    return ball(r, beta, coeff) - np.maximum(0., nu*r*r - rho*r)


def residual(r, beta, coeff, j=1):
    """U_j(r). Only the target is certain to belong to the ring."""
    peak = np.maximum(ball(0., beta, coeff), tail(r, beta, coeff))
    return np.maximum(0., np.minimum(ball(r, beta, coeff) - j, peak - 1))


def exercise(tx, rx, tau, beta, coeff, rng):
    """Construct ranks, then decode in batches without same-batch decisions."""
    d = np.linalg.norm(rx[:, None] - tx[None, :], axis=2)
    # Distance first, then transmitter coordinates, independent of input order.
    x1, x2 = (np.broadcast_to(c, d.shape) for c in tx.T)
    local = np.lexsort((x2, x1, d), axis=1).argsort(axis=1) + 1
    assert np.all((d < tau).any(axis=0))
    k = np.where(d < tau, local, len(tx)+1).min(axis=0)
    assigned = (d < tau) & (local == k)
    n = int(np.floor(np.polynomial.polynomial.polyval(tau, coeff)))
    w, u1 = ball(tau, beta, coeff), residual(tau, beta, coeff)
    assert w >= n >= k.max()
    h = np.maximum(1., d)**(-beta/2) * np.exp(2j*np.pi*rng.random(d.shape))
    decoded = np.zeros(len(tx), dtype=bool)
    floor = np.empty(len(tx))
    completion = np.zeros(len(tx), dtype=int)
    bits = 10
    for j in np.unique(k):
        uj = residual(tau, beta, coeff, j)
        assert 0 <= uj <= min(u1, w-j)
        batch = np.flatnonzero(k == j)
        assert np.all(assigned[:, batch].sum(axis=1) <= 1)
        for x in batch:
            selected = np.flatnonzero(assigned[:, x])
            assert len(selected) > 0
            earlier = local[selected] < j
            later = local[selected] > j
            required = earlier.any(axis=0)
            assert np.all(decoded[required]) and np.all(k[required] < j)
            assert np.all(earlier.sum(axis=1) == j-1)
            assert np.all(~earlier | (d[selected] <= d[selected, x, None]))
            assert np.all(~later | (d[selected] >= d[selected, x, None]))
            target = h[selected, x]
            g = h[selected] * later
            cov = g @ g.conj().T
            signal = abs(target)**2
            interference = np.diag(cov).real
            local_limit = residual(d[selected, x], beta, coeff, j)
            assert np.all(local_limit <= uj + 1e-10)
            assert np.all(interference <= local_limit*signal + 1e-10)
            overlap = abs(g) @ abs(g).T
            scale = np.sqrt(np.outer(interference, interference))
            q = np.divide(overlap, scale, out=np.zeros_like(scale), where=scale > 0)
            np.fill_diagonal(q, 1)
            p = signal / signal.sum()
            chi = p @ q @ p
            assert 0 < chi <= 1+1e-12
            actual = np.vdot(target, cov @ target).real
            worst = abs(target) @ overlap @ abs(target)
            assert actual <= worst + 1e-10
            assert worst <= uj*chi*signal.sum()**2 + 1e-10
            floor[x] = signal.sum()**2 / worst if worst > 0 else np.inf
            # Use the guaranteed ratio and reuse the stored samples.
            n_x = max(1, int(np.ceil(bits / np.log2(1 + floor[x]))))
            completion[x] = max(n_x, completion[required].max(initial=0))
        # The complete batch is released only after all its inputs were checked.
        decoded[batch] = True
    assert np.all(decoded)
    deadline = 1 if u1 == 0 else np.ceil(bits / np.log2(1 + 1/u1))
    assert completion.max() <= deadline
    return k, floor, completion


def check_symmetric_layouts(rng):
    # The origin and both horizontal neighbors are transmitter locations.
    # The four unit-distance signals at the origin must be removed one by one.
    tx = np.array([[1., 0.], [0., 1.], [0., 0.], [-1., 0.], [0., -1.]])
    coeff = [1., 4., 4.]  # Minimum separation one.
    for order in (np.arange(5), np.arange(4, -1, -1)):
        k, floor, delay = exercise(tx[order], tx[[2]], 3., 4., coeff, rng)
        np.testing.assert_array_equal(k, np.array([5, 4, 1, 2, 3])[order])
        np.testing.assert_allclose(floor, np.array([np.inf, 1., 1/4, 1/3, 1/2])[order])
        np.testing.assert_array_equal(delay, np.full(5, 32))

        # Both receivers first cancel their respective nearest signal.
        # For the two vertical transmitters the ordinate decides the order.
        # The opposite horizontal signal remains on each branch.
        k, floor, delay = exercise(tx[order], tx[[3, 0]], 3., 4., coeff, rng)
        np.testing.assert_array_equal(k, np.array([1, 4, 2, 1, 3])[order])
        np.testing.assert_allclose(floor, np.array([16/25, 8, 32/17, 16/25, 8/9])[order])
        np.testing.assert_array_equal(delay, np.full(5, 15))


def check_rank_orders(rng):
    grid = np.indices((5, 5)).reshape(2, -1).T
    receivers = np.indices((6, 6)).reshape(2, -1).T - .5
    # Spacing one with displacements below .1 gives separation at least .8.
    coeff = [1., 2/.4, 1/.4**2]
    count = 0
    for _ in range(10):
        tx = grid + rng.uniform(-.06, .06, grid.shape)
        rx = receivers + rng.uniform(-.04, .04, receivers.shape)
        for tau in (.95, 1.65, 2.4):
            for beta in (2.1, 3.5, 4., 6.):
                exercise(tx, rx, tau, beta, coeff, rng)
                count += 1
        # A single receiver exercises the full local order of 25 rounds.
        k, _, _ = exercise(tx, rx[:1], 7., 3., coeff, rng)
        np.testing.assert_array_equal(np.sort(k), np.arange(1, 26))
        count += 1
    return count


def check_thresholds(rng):
    for _ in range(250):
        beta = rng.uniform(4.01, 9.)
        tau = 10.**rng.uniform(-1.5, 1.5)
        c = rng.integers(1, 9)
        tx = rng.uniform(.2, 4., 3)
        # This upper envelope dominates c beyond tau and 2c beyond 2*tau.
        rx = np.array([1., 2./tau, c/tau**2])
        poly = np.convolve(tx, rx)
        def C(p):
            return poly @ (p/(p - np.arange(5)))
        def ell(r):
            return max(1., r)**(-beta)
        delta = C(2*beta)/(2*C(beta))*ell(1+2*tau)/ell(tau)
        w = ball(tau, beta, tx)
        assert C(beta) >= c*(w*ell(tau)+ball(2*tau, beta, tx)*ell(2*tau))
        u1 = residual(tau, beta, tx)
        assert c*ell(tau)/((1-delta)*C(beta)) < 1/w <= (1/u1 if u1 else np.inf)
        # A radius below one can give a smaller ring bound than at zero.
        # U_1 must still dominate every earlier stage.
        r = np.linspace(0., tau, 101)
        limits = residual(r, beta, tx)
        assert np.all(np.diff(limits) >= -1e-10)
        np.testing.assert_allclose(u1, max(0., np.max(tail(r, beta, tx))-1))


def check_two_rounds(rng):
    # The tail bound includes all sites outside the disk, also those
    # absent from the finite arrays used for the scheduling check.
    coeff = [1., 4/3, 4/9]
    j = tail(47., 6, coeff) / 47**6
    s, q = 3.**(-6), (145/4)**(-3)
    first, second = 1/(s+q+j), 2*s/(q+2*j)
    home, remote = s/q, (1+102/95)**6
    assert 100/np.sqrt(2)+1+3 < 75
    np.testing.assert_allclose(j, 28339 / (45 * 47**6))
    assert j < 5.85e-8 and first > 717 and second > 129
    assert home < 66 and remote < 80
    grid = np.indices((5, 5)).reshape(2, -1).T
    for _ in range(10):
        angle = rng.uniform(0, 2*np.pi, len(grid))
        shift = rng.random(2)*100
        centers = grid*100 + shift + (np.sqrt(rng.random((len(grid), 1)))
                                      * np.column_stack((np.cos(angle), np.sin(angle))))
        tx = (centers[:, None] + np.array([[-3, .5], [3, .5], [0, 0]])).reshape(-1, 2)
        rx = (centers[:, None] + np.array([[-3, 0], [3, 0]])).reshape(-1, 2)
        k, floor, _ = exercise(tx, rx, 75., 6., coeff, rng)
        np.testing.assert_array_equal(k, np.tile([1, 1, 2], len(grid)))
        assert floor[k == 1].min() >= first
        assert floor[k == 2].min() >= second
    print(f"Two rounds, J={j:.10g}, analytical lower bounds {first:.6f}, {second:.6f}")
    print(f"Local upper bounds, home {home:.6f}, remote {remote:.6f}")


if __name__ == "__main__":
    rng = np.random.default_rng(20261217)
    cases = check_rank_orders(rng)
    check_thresholds(rng)
    check_two_rounds(rng)
    check_symmetric_layouts(rng)
    print(f"Passed {cases} rank and covariance checks, 250 threshold comparisons "
          "and 10 two-round configurations, plus two symmetric layouts in both orders.")
