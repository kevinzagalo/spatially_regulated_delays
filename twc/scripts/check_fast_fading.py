#!/usr/bin/env python3
"""Check SIC and TIN paths, spans, the disk bound and mean service in Fig. 4."""
import csv
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def replay(raw, times, shape, count=4):
    """Reconstruct complete paths without the simulation's chunked sums."""
    assert (raw['seed'], raw['batch'], raw['chunk']) == (20261218, 100, 512)
    # The archived no_sic mode is TIN, including signals decoded earlier.
    assert raw['modes'].tolist() == ['sic', 'no_sic']
    rng = np.random.default_rng(20261218 if shape == 1 else [20261218,2,0])
    def draw():
        dims = (4,100,512)
        return rng.exponential(size=dims) if shape==1 else rng.gamma(2, .5, size=dims)
    stop = int(times[:, :, :, :count].max())
    paths = np.concatenate([
        draw()[:, :count].copy()
        for _ in range(math.ceil(stop / 512))
    ], axis=-1)
    losses = np.maximum(1., np.linalg.norm(raw['coordinates'], axis=1))**-4
    power = paths * losses[:, None, None]
    for k, noise in enumerate(raw['gamma0']):
        for i in range(4):
            for mode in (0, 1):
                others = [j for j in range(4) if j != i and (mode or j > i)]
                ratio = power[i] / (noise + power[others].sum(axis=0))
                bits = np.where(ratio >= .01, np.log2(1 + ratio), 0.)
                service = np.cumsum(bits, axis=-1)
                hits = [np.searchsorted(s, raw['bits']) + 1 for s in service]
                np.testing.assert_array_equal(hits, times[k, mode, i, :count])
    print('Replayed', times[:, :, :, :count].size, 'virtual first passage times.')


def check_spans(raw, times, suffix):
    assert times.shape == (3, 2, 4, 10000, 7)
    assert raw['eta0'] == .01
    np.testing.assert_array_equal(raw['gamma0'], [1.e-2, 1.e-3, 1.e-5])
    np.testing.assert_array_equal(raw['bits'], [10, 20, 50, 100, 200, 500, 1000])
    assert np.all(times > 0) and np.all(np.diff(times, axis=-1) >= 0)
    assert np.all(times[:, 0] <= times[:, 1])
    np.testing.assert_array_equal(times[:, 0, 0], times[:, 1, 0])
    assert np.all(np.diff(times, axis=0) <= 0)
    for k, db in enumerate((20, 30, 50)):
        delays = times[k].max(axis=1)
        with (ROOT / 'figures' / f'fast_delay_{db}dB.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == len(raw['bits'])
        for j, row in enumerate(rows):
            assert int(row['bits']) == raw['bits'][j]
            for rank, name in enumerate(('sic', 'no_sic')):
                t = int(row[name+suffix])
                x = delays[rank, :, j]
                assert (x < t).sum() < 9900 <= (x <= t).sum()
        last = times[k, 0, :, :, -1] == delays[0, :, -1]
        unique = last.sum(axis=0) == 1
        counts = last[:, unique].sum(axis=1)
        print(f'-{db} dB, m=1000, unique last step counts {counts}, ties {(~unique).sum()}')
        assert counts[2 if db in (20, 30) else 0] == 10000
        # TIN completion at 1,000 bits is determined by the far pair.
        tin = times[k, 1, :, :, -1]
        assert np.all(tin[2:].max(axis=0) > tin[:2].max(axis=0))
    print('Verified all 42 empirical 99th percentiles.')


def check_cdfs(times, suffix):
    """Check all plotted empirical points by direct counting and invert the CDFs."""
    for i, db in enumerate((20, 30, 50)):
        def grid(name):
            path = ROOT / 'figures' / f'fast_{name}_{db}dB.csv'
            return np.genfromtxt(path, delimiter=',', names=True)
        delay, span = grid('completion'), grid('delay')
        completion = times[i, :, :, :, 0].max(axis=1)
        for k, key in enumerate(('sic', 'no_sic')):
            expected = [(completion[k] <= z).mean() for z in delay['x']]
            np.testing.assert_array_equal(delay[key+suffix], expected)
        for key in ('sic', 'no_sic', 'geometry', 'spatial'):
            key += suffix
            assert np.all(np.diff(delay[key]) >= 0)
            assert delay['x'][np.searchsorted(delay[key], .99)] == span[key][0]
    print('All empirical CDFs and 12 crossings at 99% agree with the data.')


def check_disk():
    # For r > 6, the ring branch gives 1/eta(r) = 10^-5 r^4 + (r^2 + 14r)/9.
    roots = np.roots([1.e-5, 0, 1/9, 14/9, -100])
    radius, = [z.real for z in roots if z.imag == 0 and z.real > 6]
    count = math.floor((1 + radius/3)**2)
    assert round(radius, 2) == 23.37 and count == 77
    # For r > 6, integral_0^1 u N(r,u) du = 5r/7 + r^2/54.
    assert 23.367 < radius < 23.368 and 5*23.367/7 + 23.367**2/54 > 26.8
    a = .01
    # Gate plus integral in (32), with (1+t)^(-k) >= 1-kt.
    gate = a*(1-a) + 26.8*a**3*(1-2*a)
    integral = a*(1-4*a) + 26.8*a**3*(5-48*a)
    assert math.isclose(gate+integral, .0196474, rel_tol=1.e-14)
    gain = (gate+integral)/math.e
    probability = math.exp(math.log(count) + 1000*math.log(2) + 100000*math.log1p(-gain))
    assert 7.48e-13 < probability < 7.49e-13
    print(f'Disk radius {radius:.8f} m, count bound {count}, failure bound {probability:.12g}.')


def check_penalty():
    """Independent integration of log(1+t*l(s)/l(r)) against ring counts."""
    from fast_fading_bounds import log_penalty, RADIUS
    # t covers the plotted range, including the crossover at 1.
    t = np.unique(np.r_[0., 1., np.geomspace(.01, 6000., 201)])
    x, w = np.polynomial.legendre.leggauss(192)
    x, w = (x+1.)/2, w/2
    for r in (1., RADIUS, 6., 6.01, 23.36720253026954):
        rho, nu = 2/3, 1/9
        boundary = min(rho*r+nu*r*r, 2*rho*r)
        # Substitute x=r/s in the radial integral over s>=r.
        density = rho*r/x**2 + 2*nu*r*r/x**3
        integral = np.log1p(t[:, None]*x**4) @ (w*density)
        result = log_penalty(t, r)
        np.testing.assert_allclose(result, boundary*np.log1p(t)+integral,
                                   rtol=2.e-12, atol=1.e-13)
        linear = boundary + rho*r/3 + nu*r*r
        assert np.all(result[1:] < t[1:]*linear)
        assert np.all(np.diff(result) > 0) and result[0] == 0.
    print('The logarithmic formula agrees with radial integration on both branches.')


def check_gamma():
    """Compare -F' to direct quadrature and the single-interferer law."""
    from fast_fading_bounds import log_penalty, RADIUS, survival, _tails, _rule
    x, w = np.polynomial.legendre.leggauss(192)
    x, w = (x+1.)/2, w/2
    t = np.r_[0., np.geomspace(.01, 6000., 201)]
    for r in (1., RADIUS, 6., 23.3672):
        weighted = w*4*((2*r/3)*x**2+(r*r/9)*x-max(r*r/9-2*r/3,0.)*x**3)
        expected = (1+t[:,None]*x**4)**-2 @ weighted
        np.testing.assert_allclose(log_penalty(t,r,derivative=True), expected,
                                   rtol=2.e-12,atol=1.e-13)
    # With one interferer and no noise, H_1/(H_1+H_2) is Beta(2,2).
    np.testing.assert_allclose(survival(t,0.,(1.,),2),(1+3*t)/(1+t)**3,
                               rtol=1.e-13,atol=0.)
    # Compare one-use mean service with and without the decoding threshold.
    for noise in (1.e-2,1.e-3,1.e-5):
        for shape in (1,2):
            # Verify the ordering used by _limiting_steps independently.
            tails = list(_tails(noise))[:-1]
            for i in (0, 2):
                first, second = tails[i:i+2]
                assert first[0] == second[0] and first[1][1:] == second[1]
                assert np.all(survival(t,*first,shape) <= survival(t,*second,shape)+1.e-14)
            for gate in (.01,0.):
                means = []
                for c,b in list(_tails(noise))[:-1]:
                    edges = np.geomspace(.01, .01+50/c, 8193)
                    if not gate:
                        edges = np.r_[np.linspace(0., .01, 128,endpoint=False),edges]
                    z,wgt = _rule(edges,True)
                    gain = np.log1p(gate)*survival(gate,c,b,shape)
                    gain += np.sum(wgt*survival(z,c,b,shape)/(1+z))
                    means.append(float(gain/np.log(2.)))
                if gate:
                    assert int(np.argmin(means)) == (2 if noise in (.01, .001) else 0)
                print(f'gamma={noise}, k={shape}, gate={gate}, mean service', np.array(means))


def service_bounds(c, b):
    """Mean bits per use for Nakagami, Rayleigh desired only and Rayleigh."""
    from fast_fading_bounds import ETA0, _laplace, survival

    # Integrate the survival of the service in bits. Below log2(1+ETA0)
    # it is constant, since the decoder credits either zero or at least
    # log2(1+ETA0) bits per use.
    y = np.linspace(np.log2(1+ETA0), np.log2(1+ETA0+50/c), 65537)
    t = np.expm1(y*np.log(2.))
    # Rayleigh on the desired link alone gives E[exp(-t Z)] with
    # shape-2 interferers. The argument t/2 removes the factor 2.
    mixed = _laplace(t/2, c, b, 2)
    rayleigh = survival(t, c, b, 1)
    assert np.all(mixed <= rayleigh)
    tails = np.array([survival(t, c, b, 2), mixed, rayleigh])
    # Right and left sums bracket the integrals in exact arithmetic.
    # Both desired-power tails are at most 2 exp(-c t) without interference.
    remainder = 2*np.exp(-c*t[-1])/(c*(1+t[-1])*np.log(2.))
    jump = y[0]*tails[:, 0]
    lower = jump + np.sum(tails[:, 1:]*np.diff(y), axis=1)
    upper = jump + np.sum(tails[:, :-1]*np.diff(y), axis=1) + remainder
    return lower, upper


def check_service_order():
    """Compare desired-link and interference effects under SIC and TIN."""
    from fast_fading_bounds import LOSSES, _tails

    for db, step in ((20, 3), (30, 3), (50, 1)):
        noise = 10.**(-db/10)
        sic = list(_tails(noise))[step-1]
        # With TIN both links in a pair have the same service law.
        # Only the desired signal is excluded from the interference.
        def tin(i):
            return noise/LOSSES[i], tuple(x/LOSSES[i] for j, x in enumerate(LOSSES) if j != i)

        np.testing.assert_allclose(tin(2)[1], (9., 9., 1.))
        assert tin(0) == tin(1) and tin(2) == tin(3)
        near_lower, _ = service_bounds(*tin(0))
        for mode, link in (('SIC', sic), ('TIN', tin(2))):
            lower, upper = service_bounds(*link)
            if mode == 'TIN':
                assert np.all(upper < near_lower)
            # Changing just the desired link reduces its service. Changing
            # the interferers as well more than compensates in the cases below.
            assert upper[1] < min(lower[0], lower[2])
            if mode == 'TIN' or db == 50:
                assert lower[2] > upper[0]
            else:
                assert lower[0] > upper[2]
            print(f'-{db} dB, {mode}, mean bits/use (Nakagami, mixed, Rayleigh)',
                  lower, upper)


if __name__ == '__main__':
    from simulate_fast_fading import archive
    for shape,suffix in ((1,''),(2,'_k2')):
        print('Shape',shape)
        with np.load(archive(shape)) as data:
            samples = data['times']
            replay(data, samples, shape)
            check_spans(data, samples, suffix)
            check_cdfs(samples, suffix)
    check_disk()
    check_penalty()
    check_gamma()
    check_service_order()
