"""Numerical cross-checks for Section IV-B. Run with Python 3 and NumPy.

The finite matrices check the inequalities, not infinite-network coverage.
The spatial integral is checked separately after the change u = r0/t.
"""
import numpy as np


def loss(distance, beta):
    return np.maximum(1.0, distance) ** (-beta)  # distances in units of r0


def ring_tail(r, beta, coeff):
    """L(r,infinity) from the boundary contribution and the path-loss integral."""
    sigma, rho, nu = coeff
    v = np.maximum(1., r)
    flat = rho*(v-r) + nu*(v*v-r*r)
    far = rho*v/(beta-1) + 2*nu*v*v/(beta-2)
    return (sigma + 2*rho*r + far)*loss(r, beta) + flat


def channels(receivers, users, beta):
    """Target at zero. Each row is a receiver, each column an interferer."""
    r = np.linalg.norm(receivers, axis=1)
    d = np.linalg.norm(receivers[:, None, :] - users, axis=2)
    after_origin = (users[:, 0] > 0) | ((users[:, 0] == 0) & (users[:, 1] > 0))
    residual = (d > r[:, None]) | ((d == r[:, None]) & after_origin)
    return np.sqrt(loss(r, beta)), np.sqrt(loss(d, beta)) * residual


def check_covariance(rng):
    for k in range(240):
        m = 2 + k % 9
        h, g = channels(rng.normal(size=(m, 2)), rng.normal(size=(30, 2)),
                        rng.uniform(4.1, 7.0))
        signal = h @ h
        # A phase rotation at each receiver makes h real and nonnegative.
        z = g * np.exp(2j * np.pi * rng.random(g.shape))
        cov = z @ z.conj().T
        power = (g * g).sum(axis=1)
        gram = g @ g.T
        assert np.all(np.abs(cov) <= gram + 1e-12)
        overlap_bound = h @ gram @ h
        assert (h @ cov @ h).real <= overlap_bound + 1e-10
        np.testing.assert_allclose(overlap_bound, np.linalg.norm(h @ g)**2)
        missing = (h * h) @ (g == 0)
        support_bound = (signal - missing) @ (g * g).sum(axis=0)
        assert overlap_bound <= support_bound + 1e-10
        assert support_bound <= signal * power.sum() + 1e-10

        # Equal branch powers, one common column and m private columns.
        q = (k % 21) / 20
        g = np.column_stack((np.full(m, np.sqrt(q)), np.sqrt(1-q)*np.eye(m)))
        gain = m**2 / np.linalg.norm(g.sum(axis=0))**2
        np.testing.assert_allclose(gain, m / (1 + (m-1)*q))


def check_example():
    receivers = np.array([[-1., 0.], [1., 0.]])
    users = np.array([[-1., .5], [1., .5]])
    h, g = channels(receivers, users, 6)
    q = 4.25**(-3)
    np.testing.assert_allclose(g @ g.T, q * np.eye(2))
    np.testing.assert_allclose(h, 1)
    j = ring_tail(12., 6, (1., 4., 4.))
    gain = 2*q / (q + 2*j)
    np.testing.assert_allclose(j, 394.6 / 12**6)
    assert 1.960 < gain < 1.961
    print(f"Two receivers: Q={q:.10g}, J={j:.10g}, gain >= {gain:.9f}")


def check_boundary():
    # The first four receivers bisect the target and one interferer.
    # The last receiver is at the target, so all four interferers remain.
    users = np.array([[-2., 0.], [2., 0.], [0., -2.], [0., 2.]])
    receivers = np.vstack((users / 2, [0., 0.]))
    h, g = channels(receivers, users, 4)
    np.testing.assert_allclose(h, 1)
    np.testing.assert_allclose(np.diag(g), [0., 1., 0., 1.])
    np.testing.assert_allclose(g[-1], .25)
    np.testing.assert_array_equal((g == 0).sum(axis=1), [1, 0, 1, 0, 0])


def check_spatial_integral():
    nodes, weights = np.polynomial.legendre.leggauss(100)
    u, weights = (1.0 + nodes)/2, weights/2
    # Each coefficient pair is normalized to r0=1.
    for tx, rx in [([1, 4, 4], [1, 2, 1]), ([3, .2, 1], [2, .5, .8])]:
        poly = np.convolve(tx, rx)
        counts = np.polynomial.polynomial.polyval(1/u, poly)
        for beta in (5, 6, 8, 12):
            # Integrate the ring count against the loss derivative.
            # This also checks the boundary term for inner distances below r0.
            sigma, rho, nu = tx
            for r in (0., .1, .5, 1., 2., 4., 12., 47.):
                v = max(1., r)
                t = v/u
                ring = sigma + rho*(t+r) + nu*(t*t-r*r)
                numerical = loss(r, beta) * (weights*beta*u**(beta-1)) @ ring
                w = sigma + beta*rho*v/(beta-1) + beta*nu*v*v/(beta-2)
                np.testing.assert_allclose(ring_tail(r, beta, tx), numerical)
                np.testing.assert_allclose(numerical/loss(r, beta), w + rho*r - nu*r*r)
            # The aggregate counts and the covariance correction still use
            # the full ball polynomials for both point processes.
            c = poly @ (beta/(beta-np.arange(5)))
            c2 = poly @ (2*beta/(2*beta-np.arange(5)))
            measure = weights * beta * u**(beta-1) * counts
            np.testing.assert_allclose(measure.sum(), c)
            np.testing.assert_allclose(measure @ u**beta, c2/2)
            for tau in (.1, .5, 1., 2., 4.):
                delta = c2 * loss(1+2*tau, beta) / (2*c*loss(tau, beta))
                integral = measure @ loss(1/u+2*tau, beta)
                assert 0 < delta < .5
                assert integral >= delta*c*loss(tau, beta)*(1-1e-12)
                s = np.geomspace(1, 100, 100)  # S/S0
                assert np.all(s**2/(s-delta) >= 1/(1-delta)-1e-12)


if __name__ == "__main__":
    check_covariance(np.random.default_rng(20261217))
    check_example()
    check_boundary()
    check_spatial_integral()
    print("Passed 240 covariance cases, 240 equal-power cases, "
          "64 ring integrals and 40 aggregate integral checks.")
