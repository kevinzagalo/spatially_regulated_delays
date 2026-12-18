"""Independent checks for Fig. 3 and the fixed-gain extension in Section III-B.

Run python3 scripts/check_cellular_delay.py after simulate_cellular_delay.py.
"""
import json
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


def check_panel(db, count):
    noise = 10.**(db/10)
    suffix = '' if db == -50 else f'_{-db}dB'
    simdir = sim.ROOT/'simulations'/'cellular_delay'
    data = np.loadtxt(simdir/f'trials{suffix}.csv', delimiter=',', skiprows=1)
    summary = np.loadtxt(sim.ROOT/'figures'/f'delay_data{suffix}.csv',
                         delimiter=',', skiprows=1)
    report = json.loads((simdir/f'summary{suffix}.json').read_text())
    assert data.shape == (2000*count, 7)
    D, U, K, d, ratio = data[:, 2:].reshape(2000, count, 5).transpose(2, 0, 1)
    r = sim.RADII[db]
    np.testing.assert_array_equal(r[:-1], np.arange(1., count))
    np.testing.assert_array_equal(data[:, 0], np.repeat(np.arange(1, 2001), count))
    np.testing.assert_allclose(data[:, 1], np.tile(r, 2000), rtol=2.e-10)
    assert report['parameters']['gamma0'] == noise
    assert report['parameters']['eta0'] == .01
    assert report['tau0'] == r[-1] and report['seed'] == 20261218
    assert report['edge_earlier_stage_count'] == (D[:, -1] > d[:, -1]).sum()
    assert math.isclose(report['edge_mean'], D[:, -1].mean(), rel_tol=2.e-10)
    assert math.isclose(report['max_delay_error'], (U-D).max(), abs_tol=1.e-9)
    # Substitution of H=3, beta=4 and r>=1 into (10) and (19).
    u = 8*r/9+2*r*r/9-np.maximum(0., r*r/9-2*r/3)
    eta = 1./(noise*r**4 + u)
    B = 1000./np.log2(1+eta)
    assert math.isclose(eta[-1], .01, abs_tol=1.e-13)
    # The last entry supplies the dotted horizontal bound in each panel.
    uniform = 1000./math.log2(1.01)
    assert math.isclose(summary[-1, 4], uniform, rel_tol=2.e-10)
    assert np.all(summary[:, 4] <= summary[-1, 4])
    assert report['deadline'] == math.ceil(uniform)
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
            a = explicit(x, y, radius, 1., noise)
            b = explicit(x, y, radius, 1., noise+tail)
            np.testing.assert_allclose([a[0], b[0], a[1], a[2], b[3]],
                                       data[trial*len(r)+i, 2:], rtol=2.e-10)
            checks += 1
            floor = .5/(noise*radius**4+2*u[i])
            if floor >= .01:
                for power_order in (False, True):
                    result = explicit(x, y, radius, g, noise, power_order)
                    assert result[3] >= floor and result[0] <= 1000/math.log2(1+floor)
                    directional += 1
    print(f'{db} dB: {len(data)} archived delays, '
          f'{checks} full-order comparisons and {directional} directional cases passed.')
    # At common distances the tagged signal and the residual interference
    # are identical across panels. Invert the target delay to check this.
    interference = r**(-4)/np.expm1(1000*math.log(2)/d) - noise
    return K, D, interference


def main():
    check_thinning()
    previous = None
    for db, count in [(-20, 10), (-50, 24), (-100, 24)]:
        ranks, delays, interference = check_panel(db, count)
        if previous is not None:
            old_ranks, old_delays, old_interference = previous
            n = old_ranks.shape[1] - 1  # Omit the previous panel's own edge.
            np.testing.assert_array_equal(ranks[:, :n], old_ranks[:, :n])
            np.testing.assert_allclose(interference[:, :n], old_interference[:, :n],
                                       rtol=0., atol=1.e-12)
            assert np.all(delays[:, :n] <= old_delays[:, :n])
        previous = ranks, delays, interference
    # Equal distance, tag second by coordinates. A deliberately weak link fails.
    x, y = np.array([0., -8.]), np.zeros(2)
    assert sim.decode(x, y, 4., 1.e-5)[2] == 2
    assert math.isinf(sim.decode(np.array([0.]), np.zeros(1), 100., 1.e-5)[0])
    print('200 thinning tests, common layouts, tie and threshold stopping tests passed.')


if __name__ == '__main__':
    main()
