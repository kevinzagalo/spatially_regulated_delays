"""Independent checks for Fig. 5 and the fixed-gain extension in Section III-B.

Run python3 scripts/check_cellular_delay.py after simulate_cellular_delay.py.
"""
import math
import numpy as np
import simulate_cellular_delay as sim


def check_thinning():
    # A rejected parent can still prevent a larger mark from surviving.
    np.testing.assert_array_equal(sim.thin(np.array([0., 4., 8.]), np.zeros(3),
                                          np.array([.1, .2, .3])), [True, False, False])
    rng = np.random.default_rng(34927)
    for _ in range(200):
        x, y, t = sim.parents(rng, 60.)
        d2 = (x[:, None]-x)**2 + (y[:, None]-y)**2
        expected = ~np.any((d2 < 36.) & (t < t[:, None]), axis=1)
        assert expected[0]
        np.testing.assert_array_equal(sim.thin(x, y, t), expected)


def explicit(x, y, r, gain, noise, by_power=False):
    """Sort all transmitters, stop on a failed stage, and add residuals afresh."""
    distance = np.hypot(x+r, y)
    power = gain/np.maximum(1., distance)**4
    key = -power if by_power else distance
    order = np.lexsort((y, x, key))
    order = order[distance[order] <= 500.]
    tag = int(np.flatnonzero(order == 0)[0])
    delay, min_ratio = 0., math.inf
    for j in range(tag+1):
        ratio = power[order[j]]/(noise+power[order[j+1:]].sum())
        if ratio < .01:
            return math.inf, tag+1, math.inf, ratio
        min_ratio = min(min_ratio, ratio)
        virtual = 1000./math.log2(1+ratio)
        delay = max(virtual, delay)
    return delay, tag+1, virtual, min_ratio


def main():
    check_thinning()
    simdir = sim.ROOT/'simulations'/'cellular_delay'
    data = np.loadtxt(simdir/'trials.csv', delimiter=',', skiprows=1)
    summary = np.loadtxt(sim.ROOT/'figures'/'delay_data.csv', delimiter=',', skiprows=1)
    assert data.shape == (2000*24, 7)
    D, U, K, d, ratio = data[:, 2:].reshape(2000, 24, 5).transpose(2, 0, 1)
    r = sim.RADII
    # Substitution of H=3, beta=4 and r>=1 into Remark 11 and (19).
    u = 8*r/9+2*r*r/9-np.maximum(0., r*r/9-2*r/3)
    eta = 1./(1.e-5*r**4 + u)
    B = 1000./np.log2(1+eta)
    assert math.isclose(eta[-1], .01, abs_tol=1.e-13)
    assert np.all((d <= D) & (D <= U) & (U <= B) & (ratio >= .01))
    np.testing.assert_allclose(summary, np.column_stack(
        (r, D.mean(0), D.min(0), D.max(0), B, U.mean(0), (U-D).max(0),
         K.mean(0), (D > d).mean(0))), rtol=2.e-10, atol=1.e-9)
    # Independent formula (7) for the discarded part of the plane.
    tail = (1 + 14*500/9 + 500**2/9)/500**4
    assert math.isclose(tail, sim.TAIL, rel_tol=1.e-13)
    rng = np.random.default_rng(sim.SEED)
    gains = np.random.default_rng(12732)
    checks, directional = 0, 0
    for trial in range(32):
        x, y = sim.geometry(rng)
        g = gains.uniform(.5, 2., len(x))
        for i, radius in enumerate(r):
            a = explicit(x, y, radius, 1., 1.e-5)
            b = explicit(x, y, radius, 1., 1.e-5+tail)
            np.testing.assert_allclose([a[0], b[0], a[1], a[2], b[3]],
                                       data[trial*len(r)+i, 2:], rtol=2.e-10)
            checks += 1
            floor = .5/(1.e-5*radius**4+2*u[i])
            if floor >= .01:
                for power_order in (False, True):
                    result = explicit(x, y, radius, g, 1.e-5, power_order)
                    assert result[3] >= floor and result[0] <= 1000/math.log2(1+floor)
                    directional += 1
    # Equal distance, tag second by coordinates. A deliberately weak link fails.
    x, y = np.array([0., -8.]), np.zeros(2)
    assert sim.decode(x, y, 4.)[2] == 2
    assert math.isinf(sim.decode(np.array([0.]), np.zeros(1), 100.)[0])
    print(f'200 direct thinning tests, {len(data)} archived delays, '
          f'{checks} full-order comparisons and {directional} directional cases passed.')
    print('Tie and threshold stopping tests passed.')


if __name__ == '__main__':
    main()
