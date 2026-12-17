#!/usr/bin/env python3
"""Rayleigh SIC log-MGF bounds for reproducible SrINR CDF simulations.

The dimensionless optimization variable is b=z*p, where z=s*P0 and
p=Px/P0.  All spatial sums use the exact truncated-power logarithm.
Infinite sums are evaluated with analytical lower/upper remainder bounds;
these floating-point calculations are not interval-arithmetic certificates.

Only NumPy is required.  The neighboring checker supplies the independently
validated small-increment kernel and the scalar peak equation.
"""
from __future__ import annotations

import json
import math

import numpy as np

from check_exact_sic_bound import (
    count_bound,
    ell_at,
    inverse_count,
    peak_t,
    truncated_log,
)


def _parameters(parameters):
    values = tuple(float(parameters[key])
                   for key in ("sigma", "rho", "nu", "C", "beta"))
    sigma, rho, nu, C, beta = values
    if min(sigma, rho, nu) < 0 or C <= 0 or beta <= 2:
        raise ValueError("Require nonnegative count parameters, C>0 and beta>2")
    return values


def exact_log_kernel(z, p, ell):
    """Exact Exp(1) SIC log factor, stable for both tiny and large b=z*p.

    At large b, evaluating a quadrature of exp(b*u) or subtracting two
    large capped terms is unnecessary.  Use the positive factor
    exp(-t)+t*expm1(b-t)/(b-t), t=p/ell, in log coordinates instead.
    """
    ell = np.asarray(ell, dtype=float)
    if z < 0 or p <= 0 or np.any(ell < 0):
        raise ValueError("Require z>=0, p>0 and nonnegative path loss")
    result = np.zeros_like(ell)
    active = ell > 0
    if z == 0 or not np.any(active):
        return result
    b = z * p
    if b < 20:
        result[active] = truncated_log(z, p, ell[active])
        return result
    t = p / ell[active]
    d = b - t
    log_second = np.empty_like(t)
    negative = d < 0
    positive = d > 0
    zero = d == 0
    # t/(t-b)=1+b/(t-b) avoids subtracting logs of huge, close values.
    log_second[negative] = (
        np.log1p(b / (-d[negative]))
        + np.log(-np.expm1(d[negative]))
    )
    if np.any(positive):
        dp = d[positive]
        log_expm1 = np.empty_like(dp)
        large = dp > 50
        log_expm1[large] = dp[large] + np.log1p(-np.exp(-dp[large]))
        log_expm1[~large] = np.log(np.expm1(dp[~large]))
        log_second[positive] = np.log(t[positive]) + log_expm1 - np.log(dp)
    log_second[zero] = np.log(t[zero])
    result[active] = np.logaddexp(-t, log_second)
    if not np.all(np.isfinite(result)) or np.any(result < -1e-13):
        raise ArithmeticError("Invalid exact SIC logarithmic transform")
    return np.maximum(result, 0)


def _spatial_moment(parameters, radius, order, *, include_boundary):
    """Bound ell**order outside a disk or integrate the radial-slot remainder.

    At a geometric cutoff the ring and ball bounds have the same continuous
    part. The mass at radius r is the minimum of sigma+2*rho*r and A(r)
    if the geometry supports ring regulation. A slot remainder represents
    an integral in the count variable and has no boundary mass.
    """
    sigma, rho, nu, C, beta = _parameters(parameters)
    if radius < 1 / C:
        raise ValueError("Tail radius must be outside the flat path-loss region")
    power = order * beta
    scale = C ** (-power)
    continuous = scale * (
        rho / (power - 1) * radius ** (1 - power)
        + 2 * nu / (power - 2) * radius ** (2 - power)
    )
    if not include_boundary:
        return continuous
    mass = sigma + rho * radius + nu * radius**2
    if parameters.get("ring_regulated", False):
        mass = min(mass, sigma + 2 * rho * radius)
    return continuous + scale * mass * radius ** (-power)


def outer_tail_control(parameters, radius, epsilon=1e-4):
    """Upper-tail control for the omitted infinite exponential shot noise.

    S1 and S2 bound the sums of path losses and squared path losses outside
    radius.  The SIC residual tail is at most this uncancelled tail.  With
    a=ell(radius), its log-MGF is at most
        z*S1 + z*z*S2/(2*(1-z*a)),  0<=z<1/a.
    Therefore P(omitted residual power > delta) <= epsilon.
    """
    if not 0 < epsilon < 1:
        raise ValueError("epsilon must lie strictly between zero and one")
    _, _, _, C, beta = _parameters(parameters)
    radius = float(radius)
    S1 = _spatial_moment(parameters, radius, 1, include_boundary=True)
    S2 = _spatial_moment(parameters, radius, 2, include_boundary=True)
    a = float(ell_at(radius, C, beta))
    confidence = math.log(1 / epsilon)
    delta = S1 + math.sqrt(2 * S2 * confidence) + a * confidence
    return dict(S1=S1, S2=S2, a=a, delta=delta,
                ring_regulated=bool(parameters.get("ring_regulated", False)),
                epsilon=float(epsilon), radius=radius)


def _retained_first_moment_fraction(t):
    """E[H*1{H<t}] for Exp(1), avoiding cancellation at tiny t."""
    if t >= .1:
        return -math.expm1(-t) - t * math.exp(-t)
    return sum((-1) ** k * t ** (k + 2) / (math.factorial(k) * (k + 2))
               for k in range(16))


def exponents(b_grid, p, parameters, other_radii, target_radius,
              count_terms=8192, *, cutoff_radius=120.0):
    """Return infinite-network Chernoff exponents on a positive b=z*p grid.

    ``other_radii`` contains every non-target transmitter within
    ``cutoff_radius`` in the fixed geometry.  Geometry outside that disk
    obeys the same count constraint. Only set ring_regulated when all
    rings satisfy the stronger count constraint with these parameters.
    The universal count bound reserves
    the target's slot k_x=floor(sigma+rho*r_x+nu*r_x**2).

    ``count`` is the proposed spatial exponent with an analytical upper
    remainder; ``count_lower`` bounds the same exact spatial series from
    below.  ``geometry`` retains the supplied actual radii and uses an
    uncancelled outer-tail bound.  Any finite grid yields valid Chernoff
    upper estimates, though it need not attain the continuous infimum.
    """
    sigma, rho, nu, C, beta = _parameters(parameters)
    b_grid = np.asarray(b_grid, dtype=float)
    other_radii = np.asarray(other_radii, dtype=float)
    if b_grid.ndim != 1 or np.any(b_grid < 0) or not np.all(np.isfinite(b_grid)):
        raise ValueError("b_grid must be a finite nonnegative one-dimensional grid")
    if p <= 0 or not math.isfinite(p):
        raise ValueError("Require positive finite target power")
    if target_radius < 0 or not math.isfinite(target_radius):
        raise ValueError("The target distance must be finite and nonnegative")
    if (other_radii.ndim != 1 or np.any(other_radii < 0)
            or not np.all(np.isfinite(other_radii))):
        raise ValueError("other_radii must contain finite nonnegative distances")
    if np.any(other_radii > cutoff_radius * (1 + 1e-12)):
        raise ValueError("A supplied transmitter lies beyond cutoff_radius")
    if target_radius > cutoff_radius:
        raise ValueError("The target must lie in the simulated disk")
    slot = math.floor(sigma + rho * target_radius + nu * target_radius ** 2)
    if slot < 1:
        raise ValueError("The count envelope cannot accommodate the target")
    all_radii = np.sort(np.r_[other_radii, target_radius])
    if np.any(np.arange(1, len(all_radii) + 1)
              > sigma + rho * all_radii + nu * all_radii ** 2 + 1e-10):
        raise ValueError("The supplied geometry violates the radial count bound")

    z_grid = b_grid / p
    outer = outer_tail_control(parameters, cutoff_radius)
    other_ell = ell_at(other_radii, C, beta)
    if rho == nu == 0:
        n = math.floor(sigma)
        slot_radii = np.zeros(n)
        rN = rNp1 = math.inf
        M1 = M2 = lower_M1 = aN = 0.0
    else:
        n = max(int(count_terms), slot, math.floor(sigma) + 1,
                math.ceil(sigma + rho / C + nu / C ** 2) + 1)
        while True:
            rN = float(inverse_count(n, sigma, rho, nu))
            aN = float(ell_at(rN, C, beta))
            if not len(z_grid) or np.max(z_grid) * aN < .8:
                break
            n *= 2
        slot_radii = inverse_count(np.arange(1, n + 1), sigma, rho, nu)
        rNp1 = float(inverse_count(n + 1, sigma, rho, nu))
        M1 = _spatial_moment(parameters, rN, 1, include_boundary=False)
        M2 = _spatial_moment(parameters, rN, 2, include_boundary=False)
        lower_M1 = _spatial_moment(parameters, rNp1, 1, include_boundary=False)
    slot_ell = ell_at(slot_radii, C, beta)
    slot_ell = np.delete(slot_ell, slot - 1)

    count_partial = np.zeros_like(b_grid)
    count_tail_upper = np.zeros_like(b_grid)
    count_tail_lower = np.zeros_like(b_grid)
    geometry_partial = np.zeros_like(b_grid)
    geometry_tail_upper = np.zeros_like(b_grid)
    peak_values = np.zeros_like(b_grid)
    for i, (b, z) in enumerate(zip(b_grid, z_grid)):
        if b == 0:
            continue
        root = peak_t(float(z), p)
        peak_values[i] = root
        peak_ell = min(1.0, p / root)
        count_partial[i] = math.fsum(exact_log_kernel(
            float(z), p, np.minimum(slot_ell, peak_ell)))
        if rho + nu > 0:
            count_tail_upper[i] = z * M1 + z * z * M2 / (2 * (1 - z * aN))
            # Jensen: log E[e^(zY)] >= z E[Y].  The retained first-moment
            # fraction increases as ell decreases, hence this tail integral
            # is a lower bound on the omitted decreasing-majorant series.
            retained = _retained_first_moment_fraction(
                p / float(ell_at(rNp1, C, beta)))
            count_tail_lower[i] = z * retained * lower_M1
        geometry_partial[i] = math.fsum(exact_log_kernel(float(z), p, other_ell))
        if z * outer["a"] < 1:
            geometry_tail_upper[i] = (
                z * outer["S1"]
                + z * z * outer["S2"] / (2 * (1 - z * outer["a"]))
            )
        else:
            # This remainder estimate is unavailable; other grid points and
            # the count bound remain usable.  Never continue it past its pole.
            geometry_tail_upper[i] = math.inf

    count = count_partial + count_tail_upper
    lower = count_partial + count_tail_lower
    geometry = geometry_partial + geometry_tail_upper
    if np.any(lower > count + 1e-11 * np.maximum(1, count)):
        raise ArithmeticError("Count-series tail bounds are inconsistent")
    if np.any(geometry_partial > count + 1e-10 * np.maximum(1, count)):
        raise ArithmeticError("Finite geometry exceeds the universal spatial bound")
    return dict(
        b_grid=b_grid, z_grid=z_grid, count=count, count_lower=lower,
        geometry=geometry, count_partial=count_partial,
        count_tail_upper=count_tail_upper, count_tail_lower=count_tail_lower,
        geometry_partial=geometry_partial, geometry_tail_upper=geometry_tail_upper,
        count_tail_bracket_width=count_tail_upper - count_tail_lower,
        count_terms=n, target_slot=slot, count_tail_radius=rN,
        count_tail_first_moment=M1, count_tail_second_moment=M2,
        outer_tail=outer, peak_t=peak_values,
    )


def self_check():
    """Compare the analytic count remainder with independent quadrature."""
    parameters = dict(sigma=1., rho=2/3, nu=1/9, C=1., beta=4.)
    # Check the layer integral for both physical tail moments by using
    # t=r/u, 0<u<1, and integrating the smaller of the two count bounds.
    ring_parameters = dict(parameters, ring_regulated=True)
    nodes, weights = np.polynomial.legendre.leggauss(32)
    u = (nodes + 1) / 2
    errors = []
    for r in (3., 6., 12., 120.):
        t = r / u
        ball = 1 + 2*t/3 + t**2/9
        ring = 1 + 2*(t+r)/3 + (t**2-r**2)/9
        for q in (1, 2):
            reference = np.dot(weights/2, 4*q*(u/r)**(4*q)*np.minimum(ball, ring)/u)
            actual = _spatial_moment(ring_parameters, r, q, include_boundary=True)
            old = _spatial_moment(parameters, r, q, include_boundary=True)
            errors.append(abs(actual / reference - 1))
            assert errors[-1] < 1e-12
            assert actual <= old and ((r <= 6) == (actual == old))
            assert (_spatial_moment(ring_parameters, r, q, include_boundary=False)
                    == _spatial_moment(parameters, r, q, include_boundary=False))
    # Moving one point from distance 0.1 to 0 preserves its power and slot.
    for target, others_at_zero in [(0., [3., 3.]), (3., [0., 3.])]:
        grid = np.array([0., .1, 1.])
        a = exponents(grid, 1., parameters, others_at_zero, target, 128)
        b = exponents(grid, 1., parameters, np.maximum(others_at_zero, .1),
                      max(target, .1), 128)
        for key in ("count", "geometry", "target_slot"):
            np.testing.assert_allclose(a[key], b[key])
    # A finite subset satisfying the same count bound, including target r=3.
    others = np.array([3., 5.2, 5.2, 8., 8., 10.])
    cases = []
    for p in [.003, .012345679012345678, .05]:
        z_values = np.array([0., .2, .7, 1., 10., 100.])
        out = exponents(z_values * p, p, parameters, others, 3., count_terms=2048)
        for i, z in enumerate(z_values[1:], 1):
            numerical = count_bound(float(z), p, parameters,
                                    target_radius=3., terms=4096)
            assert out["count_lower"][i] <= numerical["upper"] + 1e-10
            assert numerical["lower"] <= out["count"][i] + 1e-10
            cases.append(dict(p=p, z=float(z), analytic_lower=float(out["count_lower"][i]),
                              analytic_upper=float(out["count"][i]),
                              quadrature_lower=numerical["lower"],
                              quadrature_upper=numerical["upper"]))
    # At large b, compare against a positive closed form evaluated in long
    # double arithmetic, independent of the module's log-coordinate branches.
    kernel_errors = []
    for b in [20., 80., 120.]:
        for t in [1e-5, .1, 1., b, 2*b, 1e6]:
            tt, bb = np.longdouble(t), np.longdouble(b)
            ratio = np.expm1(bb - tt) / (bb - tt) if bb != tt else np.longdouble(1)
            reference = float(np.log(np.exp(-tt) + tt * ratio))
            computed = float(exact_log_kernel(b, 1., np.asarray(1/t)))
            error = abs(computed - reference) / max(1., abs(reference))
            assert error < 2e-13, (b, t, error)
            kernel_errors.append(error)
    return dict(status="passed", count_remainder_cases=len(cases),
                large_parameter_kernel_cases=len(kernel_errors),
                maximum_large_parameter_kernel_scaled_error=max(kernel_errors),
                ring_moment_cases=len(errors), max_ring_moment_relative_error=max(errors),
                outer_tail=outer_tail_control(ring_parameters, 120.), cases=cases)


if __name__ == "__main__":
    print(json.dumps(self_check(), indent=2))
