#!/usr/bin/env python3
"""Reproduce the corrected analytical figures using only the Python standard library.

These CSVs evaluate bounds; they contain no simulated or experimental observations.
All powers and SINR ratios are linear internally. Distances are in meters.
"""
from pathlib import Path
import csv
import json
import math

ROOT = Path(__file__).resolve().parents[1]
PARAMETERS = dict(H=3.0, sigma=1.0, rho=2/3, nu=1/9,
                  beta=4.0, r0=1.0, gamma0=0.1, m=1000, eta0=0.1)


def ell(r, p):
    return max(1.0, r/p['r0'])**(-p['beta'])


def W(r, p):
    """Ball bound on exterior shot noise in units of ell(r)."""
    v, beta = max(r, p['r0']), p['beta']
    return (p['sigma'] + beta*p['rho']*v/(beta-1)
            + beta*p['nu']*v*v/(beta-2))


def ring_bound(r, p):
    """L(r, infinity) for the ring count sigma + rho*(R+r) + nu*(R²-r²)."""
    return ell(r, p)*(W(r, p) + p['rho']*r - p['nu']*r*r)


def eta(r, p, *, use_ring=True):
    bound = W(r, p)
    if use_ring:
        # Take the smaller of the two bounds, then the worst preceding stage.
        bound = max(W(0, p), bound - max(0., p['nu']*r*r - p['rho']*r))
    # Both bounds count the target once. It contributes no interference.
    return 1/(max(0., bound-1) + p['gamma0']/ell(r, p))


def tau(threshold, p, *, use_ring=True):
    ceiling = eta(0, p, use_ring=use_ring)
    if threshold > ceiling:
        return None
    if threshold == ceiling:
        return p['r0']
    lo, hi = p['r0'], p['r0']
    while eta(hi, p, use_ring=use_ring) > threshold:
        hi *= 2
    for _ in range(90):
        mid = (lo+hi)/2
        if eta(mid, p, use_ring=use_ring) >= threshold:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def check_envelope(p):
    """Check L by quadrature and the running maximum directly on a grid."""
    scenarios = [p, dict(p, r0=8., beta=6.),
                 dict(p, sigma=.1, rho=.01, nu=.04, beta=3.)]
    errors = []
    for q in scenarios:
        beta, rho, nu = q['beta'], q['rho'], q['nu']
        for r in [0., .1, 1., 3., 6., 8., 10., 50.]:
            # Integrate at unit gain up to v, then use u=v/s and Simpson's rule.
            v = max(r, q['r0'])
            def integrand(u):
                return ell(v, q)*(rho*v*u**(beta-2) + 2*nu*v*v*u**(beta-3))
            n = 512
            tail = (integrand(0.) + integrand(1.) + math.fsum(
                (4 if i % 2 else 2)*integrand(i/n) for i in range(1, n)))/(3*n)
            integral = ((q['sigma']+2*rho*r)*ell(r, q)
                        + (rho + nu*(v+r))*(v-r) + tail)
            errors.append(abs(integral-ring_bound(r, q))/integral)
        running = 0.
        previous = math.inf
        for k in range(1001):
            r = k/20
            residual = min(W(r, q), ring_bound(r, q)/ell(r, q)) - 1
            running = max(running, residual)
            value = eta(r, q)
            assert math.isclose(value, 1/(running+q['gamma0']/ell(r, q)), rel_tol=1e-12)
            assert value <= previous and value >= eta(r, q, use_ring=False)
            previous = value
        ceiling = eta(0, q)
        assert tau(ceiling, q) == q['r0']
        assert tau(ceiling*(1+1e-12), q) is None
        assert math.isclose(eta(tau(ceiling/2, q), q), ceiling/2, rel_tol=1e-12)
    assert max(errors) < 1e-10
    return dict(integral_cases=len(errors), max_relative_error=max(errors),
                running_maximum_grid_cases=1001*len(scenarios))


def write_csv(name, fields, rows):
    with (ROOT/'figures'/name).open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


def main():
    p = PARAMETERS
    validation = check_envelope(p)
    rs = [i/10 for i in range(201)]
    values = [eta(r,p) for r in rs]
    assert all(a >= b for a,b in zip(values,values[1:]))
    assert all(eta(r,p) <= ell(r,p)/p['gamma0'] for r in rs)
    write_csv('sinr_bounds.csv', ['r','eta_dB','snr_dB'],
              [(r,10*math.log10(eta(r,p)),10*math.log10(ell(r,p)/p['gamma0'])) for r in rs])
    coverage = []
    feasible_counts = {}
    for db in [-50,-20,-10]:
        pp = {**p,'gamma0':10**(db/10)}
        # Include the exact feasibility endpoint, without joining it to a fake zero radius.
        endpoint = 10*math.log10(eta(0,pp))
        thresholds = [-30+i/10 for i in range(301) if -30+i/10 < endpoint]
        thresholds.append(endpoint)
        rows = []
        for tdb in thresholds:
            threshold = eta(0,pp) if tdb == endpoint else 10**(tdb/10)
            radius = tau(threshold,pp)
            assert radius is not None and radius >= pp['r0']
            assert math.isclose(eta(radius,pp), threshold, rel_tol=1e-10)
            ball_radius = tau(threshold, pp, use_ring=False)
            assert radius + 1e-10 >= ball_radius
            rows.append((tdb,radius,ball_radius))
        assert all(a[1] >= b[1] for a,b in zip(rows,rows[1:]))
        assert tau(eta(0,pp)*1.001,pp) is None
        write_csv(f'tau_{abs(db)}dB.csv',['eta0_dB','tau0','ball_only'],rows)
        coverage.append(dict(gamma0_dB=db,eta0_max_dB=endpoint,tau_at_eta0=tau(p['eta0'],pp)))
        feasible_counts[str(db)] = len(rows)
    radius = tau(p['eta0'],p)
    deadline = p['m']/math.log2(1+p['eta0'])
    rows=[]
    for i in range(121):
        r=radius*i/120
        delay=p['m']/math.log2(1+eta(r,p))
        assert delay <= deadline*(1+1e-12)
        rows.append((r,delay,deadline))
    write_csv('delay_bounds.csv',['r','bound_delay','deadline'],rows)
    assert math.ceil(deadline)*math.log2(1+p['eta0']) >= p['m']
    # Compare using the same subtraction of the target in both cases.
    example = dict(p, gamma0=1e-5, eta0=.01)
    ball = tau(example['eta0'], example, use_ring=False)
    combined = tau(example['eta0'], example)
    assert combined > ball > p['rho']/p['nu']
    comparison = dict(gamma0_dB=-50, eta0_dB=-20, ball_only_m=ball,
                      ball_and_ring_m=combined, gain_percent=100*(combined/ball-1))
    report=dict(parameters=p, eta_at_zero=eta(0,p), tau0=radius,
                delay_bound=deadline, T=math.ceil(deadline),
                coverage=coverage,feasible_curve_rows=feasible_counts,
                ring_checks=validation, coverage_comparison=comparison,
                checks=['SINR lower bound does not exceed interference-free SNR',
                        'SINR bound nonincreasing in distance',
                        'Ring bound agrees with independent numerical integration',
                        'SIC prefix bound includes the path-loss plateau and clipping at zero',
                        'Coverage distances are positive and satisfy the defining equation',
                        'Infeasible thresholds omitted, not assigned negative roots',
                        'Delay bound respects deadline throughout certified disk',
                        'Integer span serves at least m bits at threshold rate'])
    (ROOT/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
