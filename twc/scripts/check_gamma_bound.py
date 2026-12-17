#!/usr/bin/env python3
"""Targeted checks of the SIC cap, spatial exponent, and Gamma closed form.

Requires Python and NumPy only. Run from any directory; the report is written
to twc/gamma-validation.json. These numerical checks supplement the
manuscript's proof; they do not establish the inequalities for all parameters.
"""

import json
import math
from pathlib import Path

import numpy as np


def lower_gamma_series(a, x):
    """Unnormalized lower incomplete Gamma, for x < a + 1."""
    if x == 0:
        return 0.0
    term = total = 1.0 / a
    for n in range(1, 10000):
        term *= x / (a + n)
        total += term
        if abs(term) <= abs(total) * 2e-16:
            return math.exp(a * math.log(x) - x) * total
    raise ArithmeticError("Lower Gamma series did not converge")


def upper_gamma_cf(a, x):
    """Unnormalized upper incomplete Gamma, for x >= a + 1."""
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for n in range(1, 10000):
        an = -n * (n - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        factor = d * c
        h *= factor
        if abs(factor - 1.0) <= 4e-16:
            return math.exp(a * math.log(x) - x) * h
    raise ArithmeticError("Upper Gamma continued fraction did not converge")


def gamma_difference(a, lo, hi):
    """Gamma(a, lo) - Gamma(a, hi), avoiding subtraction near Gamma(a)."""
    assert 0 < lo < hi and a > 0
    if hi < a + 1:
        return lower_gamma_series(a, hi) - lower_gamma_series(a, lo)
    if lo >= a + 1:
        return upper_gamma_cf(a, lo) - upper_gamma_cf(a, hi)
    return math.gamma(a) - lower_gamma_series(a, lo) - upper_gamma_cf(a, hi)


NODES, WEIGHTS = np.polynomial.legendre.leggauss(96)


def quadrature(func, lo, hi, logarithmic=False):
    # Geometric subintervals resolve fractional powers near a small lower bound.
    intervals = max(1, math.ceil(math.log10(hi / lo))) if logarithmic else 1
    edges = np.geomspace(lo, hi, intervals + 1) if logarithmic else [lo, hi]
    value = 0.0
    for left, right in zip(edges[:-1], edges[1:]):
        half = (right - left) / 2
        samples = (right + left) / 2 + half * NODES
        value += half * float(np.dot(WEIGHTS, func(samples)))
    return value


def gamma_integral(a, ratio, b):
    return a * b ** (-a) * gamma_difference(a, b / (1 + ratio), b)


def upper_gamma(a, x):
    if x == 0:
        return math.gamma(a)
    if x < a + 1:
        return math.gamma(a) - lower_gamma_series(a, x)
    return upper_gamma_cf(a, x)


def regularized_lower_gamma(a, x):
    """Lower Gamma(a,x)/Gamma(a), without forming a large factorial."""
    if x == 0:
        return 0.0
    if x >= a + 1:
        # In the tested range this branch has a <= 100, so the unnormalized
        # upper Gamma is representable. The small-x branch also handles much
        # larger integer a without an overflowing Gamma(a).
        return 1.0 - upper_gamma_cf(a, x) / math.gamma(a)
    term = total = 1.0 / a
    for n in range(1, 10000):
        term *= x / (a + n)
        total += term
        if abs(term) <= abs(total) * 2e-16:
            return math.exp(a * math.log(x) - x - math.lgamma(a)) * total
    raise ArithmeticError("Regularized lower Gamma series did not converge")


def rayleigh_cap_increment(z, p, ell):
    """E exp(z min(h*ell,p))-1 for h~Exp(1), evaluated independently."""
    ell = np.asarray(ell)
    gap = 1.0 - z * ell
    return z * ell * (-np.expm1(-gap * p / ell)) / gap


def cap_exponent_series(z, p, sigma, rho, nu, C, beta):
    """The manuscript's positive Rayleigh moment series for A(z)-B(z;p)."""
    q1, q2 = 1 / beta, 2 / beta
    tail1, tail2 = upper_gamma(1 + q1, p), upper_gamma(1 + q2, p)
    result = 0.0
    for k in range(1, 1000):
        lgf = math.lgamma(k + 1)
        below = regularized_lower_gamma(k + 1, p)
        plateau = below + math.exp(k * math.log(p) - lgf - p)
        radial1 = below + math.exp((k - q1) * math.log(p) - lgf) * tail1
        radial2 = below + math.exp((k - q2) * math.log(p) - lgf) * tail2
        term = z ** k * (
            sigma * plateau
            + rho / C * k / (k - q1) * radial1
            + nu / C ** 2 * k / (k - q2) * radial2
        )
        result += term
        if k > max(20, z * p + 5) and term < 2e-15 * result:
            return result
    raise ArithmeticError("Capped spatial exponent series did not converge")


def full_exponent_series(z, sigma, rho, nu, C, beta):
    result = 0.0
    for k in range(1, 10000):
        term = z ** k * (
            sigma + rho / C * k / (k - 1 / beta)
            + nu / C ** 2 * k / (k - 2 / beta)
        )
        result += term
        if k > 20 and term < 2e-15 * result:
            return result
    raise ArithmeticError("Full spatial exponent series did not converge")


def radial_envelope_quadrature(increment, sigma, rho, nu, C, beta):
    """Direct radial integration, independent of the moment expansion.

    For r>1/C, substitute ell=(Cr)^(-beta), followed by t=ell^(1-q).
    This removes the integrable endpoint singularity for q=1/beta,2/beta.
    Geometric subdivisions resolve a small received-power cap.
    """
    plateau = float(increment(1.0))
    radial = []
    edges = [0.0, 1e-8, 1e-6, 1e-4, 0.01, 0.1, 1.0]
    for j in [0, 1]:
        q = (j + 1) / beta

        def integrand(t):
            ell = t ** (1 / (1 - q))
            return increment(ell) / ell

        integral = sum(quadrature(integrand, lo, hi)
                       for lo, hi in zip(edges[:-1], edges[1:]))
        radial.append((plateau / (j + 1) + integral / (beta * (1 - q)))
                      / C ** (j + 1))
    return sigma * plateau + rho * radial[0] + 2 * nu * radial[1]


def cap_exponent_quadrature(z, p, sigma, rho, nu, C, beta):
    return radial_envelope_quadrature(
        lambda ell: rayleigh_cap_increment(z, p, ell),
        sigma, rho, nu, C, beta,
    )


def check_sic_cap():
    spatial_cases = []
    for beta, C in [(2.6, 0.3), (4.0, 1.0), (7.0, 2.0)]:
        parameters = dict(sigma=1.7, rho=0.4, nu=0.2, C=C, beta=beta)
        for p in [0.03, 0.3, 2.0, 20.0, 80.0]:
            for z in [0.01, 0.2, 0.7]:
                series = cap_exponent_series(z, p, **parameters)
                direct = cap_exponent_quadrature(z, p, **parameters)
                full = full_exponent_series(z, **parameters)
                # Integrate the removed positive tail directly, rather than
                # obtaining B solely by subtracting nearly equal A values.
                B_direct = radial_envelope_quadrature(
                    lambda ell: z * ell * np.exp(-(1 - z * ell) * p / ell)
                    / (1 - z * ell), **parameters,
                )
                error = abs(series - direct) / max(direct, 1e-300)
                assert error < 2e-9, (parameters, p, z, error)
                assert 0 <= series <= full + 2e-12 * full
                assert B_direct >= 0
                assert abs(full - series - B_direct) < 2e-9 * full
                spatial_cases.append({
                    **parameters, "p": p, "s_tilde": z,
                    "capped_exponent_series": series,
                    "capped_exponent_radial_quadrature": direct,
                    "relative_error": error,
                    "full_exponent_A": full,
                    "B_from_positive_tail_quadrature": B_direct,
                })

    limit_cases = []
    for beta in [2.6, 4.0, 7.0]:
        parameters = dict(sigma=1.7, rho=0.4, nu=0.2, C=0.8, beta=beta)
        for z in [0.2, 0.5, 0.7]:
            full = full_exponent_series(z, **parameters)
            p_grid = [1e-16, 1e-10, 1e-4, 0.1, 1.0, 10.0, 100.0]
            values = [cap_exponent_series(z, p, **parameters) for p in p_grid]
            assert np.all(np.diff(values) >= -2e-12 * full)
            assert values[0] < 0.01 * full
            assert abs(values[-1] - full) < 2e-11 * full
            limit_cases.append({
                "beta": beta, "s_tilde": z, "p_grid": p_grid,
                "capped_exponents": values, "full_exponent_A": full,
                "small_p_ratio_to_A": values[0] / full,
                "large_p_relative_difference_from_A": abs(values[-1] / full - 1),
            })

    mgf_cases = []
    parameters = dict(sigma=2.0, rho=1.0, nu=0.25, C=1.0, beta=4.0)
    # The target is at radius 0.1; all six radii obey this ball-count envelope.
    radii = np.array([0.1, 0.5, 1.0, 2.0, 3.0, 5.0])
    assert np.all(np.arange(1, 7) <= 2 + radii + 0.25 * radii ** 2)
    ell = np.maximum(1.0, radii[1:]) ** (-4.0)
    for p in [0.03, 0.3, 2.0, 20.0]:
        for z in [0.01, 0.2, 0.7]:
            cap_increment = rayleigh_cap_increment(z, p, ell)
            truncated_increment = (cap_increment
                                   - np.expm1(z * p) * np.exp(-p / ell))
            exact_log_mgf = float(np.log1p(truncated_increment).sum())
            cap_log_mgf = float(np.log1p(cap_increment).sum())
            envelope = cap_exponent_series(z, p, **parameters)
            assert -2e-12 <= exact_log_mgf <= cap_log_mgf + 2e-12
            assert cap_log_mgf <= envelope + 2e-12
            mgf_cases.append({
                "p": p, "s_tilde": z,
                "exact_truncated_log_MGF": exact_log_mgf,
                "finite_cap_log_MGF": cap_log_mgf,
                "spatial_cap_exponent": envelope,
            })

    rng = np.random.default_rng(1729)
    chain_checks = 0
    largest_relative_excess = 0.0
    for n in [1, 2, 5, 20, 100]:
        for _ in range(200):
            powers = np.exp(rng.uniform(-12, 12, n))
            target = int(rng.integers(n))
            p = powers[target]
            cap_sum = float(np.minimum(np.delete(powers, target), p).sum())
            for power in powers[powers >= p]:
                interference = float(powers[powers < power].sum())
                relative_excess = (p / power * interference - cap_sum) / max(
                    cap_sum, 1e-300
                )
                largest_relative_excess = max(largest_relative_excess,
                                             relative_excess)
                assert relative_excess <= 5e-13
                chain_checks += 1

    monotonicity_cases = []
    parameters = dict(sigma=1.0, rho=0.05, nu=0.02, C=1.0, beta=4.0)
    p_grid = np.geomspace(0.1, 30.0, 14)
    # A common grid in u=s_tilde*p makes the admissible candidate sets nested
    # as p increases, matching the analytic change of variables in the proof.
    u_grid = np.geomspace(1e-6, 29.99, 300)
    for threshold in [0.2, 0.7, 2.0]:
        bounds = []
        for p in p_grid:
            candidates = [0.0]  # log(1), attained as s_tilde decreases to zero
            for u in u_grid[u_grid < p]:
                z = float(u / p)
                cap = cap_exponent_quadrature(z, float(p), **parameters)
                candidates.append(cap + z * 0.1 - u / threshold)
            bounds.append(math.exp(min(candidates)))
        assert np.all(np.diff(bounds) <= 2e-10), (threshold, bounds)
        monotonicity_cases.append({
            "decoding_threshold": threshold, "gamma0": 0.1,
            "p_grid": p_grid.tolist(), "sampled_optimized_delay_bounds": bounds,
        })
    assert any(min(case["sampled_optimized_delay_bounds"]) < 0.5
               for case in monotonicity_cases)
    return {
        "spatial_series_case_count": len(spatial_cases),
        "maximum_spatial_series_relative_error": max(c["relative_error"]
                                                       for c in spatial_cases),
        "B_nonnegative_and_cap_not_above_full_in_all_cases": True,
        "spatial_series_cases": spatial_cases,
        "cap_limit_cases": limit_cases,
        "exact_truncated_MGF_cases": mgf_cases,
        "all_predecessor_dominance": {
            "finite_configuration_count": 1000, "stage_checks": chain_checks,
            "inequality": "(P_x/P_w)*I_w <= sum_{v != x} min(P_v,P_x), P_w >= P_x",
            "maximum_relative_excess": largest_relative_excess,
            "random_seed": 1729,
        },
        "power_monotonicity": {
            "parameters": parameters,
            "optimization": "Nested sampled u=s_tilde*p grids, with s_tilde<1; every candidate is an upper bound.",
            "cases": monotonicity_cases,
        },
    }


def main():
    identity_cases = []
    for a in [0.25, 0.6, 1.0, 1.5, 2.7, 5.0]:
        for ratio in [0.1, 1.0, 10.0, 100.0]:
            for b in [0.05, 0.5, 2.0, 10.0]:
                q = (1 + ratio) ** (-a)
                closed = gamma_integral(a, ratio, b)
                direct = quadrature(
                    lambda t: np.exp(-b * t ** (1 / a)), q, 1.0, True
                )
                # Integral before the relaxation used to obtain the Gamma form.
                before_relaxation = quadrature(
                    lambda t: np.exp(-b / np.expm1(-np.log(t) / a)),
                    q, 1.0, True,
                )
                error = abs(closed - direct) / max(abs(direct), 1e-300)
                assert closed > 0, (a, ratio, b, closed)
                assert error < 2e-11, (a, ratio, b, error)
                assert before_relaxation <= closed + 2e-12
                identity_cases.append({
                    "theta_over_ln2": a,
                    "p_over_gamma0": ratio,
                    "s_tilde_times_p": b,
                    "gamma_integral": closed,
                    "direct_integral": direct,
                    "relative_error": error,
                    "integral_before_relaxation": before_relaxation,
                })

    # Independent integer-shape reference, Gamma(n,x)=(n-1)!e^-x sum x^k/k!.
    integer_errors = []
    for a in [1, 2, 3, 5]:
        lo, hi = 0.75, 4.5
        reference = math.factorial(a - 1) * (
            math.exp(-lo) * sum(lo ** k / math.factorial(k) for k in range(a))
            - math.exp(-hi) * sum(hi ** k / math.factorial(k) for k in range(a))
        )
        err = abs(gamma_difference(a, lo, hi) - reference) / reference
        assert err < 2e-13
        integer_errors.append(err)

    # Fixed two-point geometry inside the unit path-loss plateau: one target
    # and one independent Exp(1) interferer, with P0=1, gamma0=0.1. The count
    # envelope sigma=2, rho=nu=0 gives A(s)=2s/(1-s), and the SIC-aware
    # exponent A(s)-B(s;p)=2s*(1-exp(-(1-s)*p))/(1-s).
    # Condition on target power p. SIC removes the interferer if its power
    # exceeds p, hence I=h*1{h<p}. Its transform is a one-dimensional integral
    # plus the atom at I=0. This is a finite-configuration check of the bound,
    # not a simulation of a stationary network.
    finite_cases = []
    gamma0 = 0.1
    for a in [0.5, 1.0, 2.7]:
        for p in [6.0, 20.0]:
            q = (1 + p / gamma0) ** (-a)
            transform = quadrature(
                lambda h: np.exp(-h) * (1 + p / (h + gamma0)) ** (-a),
                0.0, p,
            ) + math.exp(-p) * q
            candidates = []
            old_candidates = []
            for s in np.geomspace(1e-5, 0.7, 800):
                s = float(s)
                A = 2 * s / (1 - s)
                cap = 2 * float(rayleigh_cap_increment(s, p, 1.0))
                bound = q + math.exp(cap + s * gamma0) * gamma_integral(
                    a, p / gamma0, s * p
                )
                candidates.append((bound, s))
                old_candidates.append(q + math.exp(A + s * gamma0)
                                      * gamma_integral(a, p / gamma0, s * p))
            bound, s = min(candidates)
            old_bound = min(old_candidates)
            assert q <= transform <= bound + 2e-12
            assert bound <= old_bound + 2e-12
            finite_cases.append({
                "theta_over_ln2": a,
                "p": p,
                "gamma0": gamma0,
                "noise_floor_transform": q,
                "conditional_transform": transform,
                "gamma_bound_on_sampled_s_grid": bound,
                "previous_untruncated_gamma_bound_on_same_grid": old_bound,
                "bound_reduction": old_bound - bound,
                "selected_s_tilde": s,
                "zeta_for_sampled_bound": -math.log(bound),
            })
    assert any(case["gamma_bound_on_sampled_s_grid"] < 0.9 for case in finite_cases)
    assert any(case["bound_reduction"] > 1e-6 for case in finite_cases)
    sic_cap_checks = check_sic_cap()

    report = {
        "status": "passed",
        "scope": "Numerical spot checks supplement, but do not replace, the proof.",
        "identity_case_count": len(identity_cases),
        "maximum_identity_relative_error": max(c["relative_error"] for c in identity_cases),
        "positive_gamma_difference_in_all_cases": True,
        "relaxation_inequality_in_all_cases": True,
        "integer_gamma_reference_case_count": len(integer_errors),
        "maximum_integer_reference_relative_error": max(integer_errors),
        "finite_configuration": {
            "sigma": 2, "rho": 0, "nu": 0,
            "description": "One target and one independent Exp(1) interferer on the unit path-loss plateau; target power is conditioned upon.",
            "A": "2*s_tilde/(1-s_tilde)",
            "A_minus_B": "2*s_tilde*(1-exp(-(1-s_tilde)*p))/(1-s_tilde)",
            "optimization": "Minimum of 800 sampled admissible s_tilde values; each candidate is an upper bound. No claim of exact continuous optimization.",
            "cases": finite_cases,
        },
        "sic_cap_checks": sic_cap_checks,
        "identity_cases": identity_cases,
    }
    output = Path(__file__).resolve().parents[1] / "gamma-validation.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "status": report["status"],
        "identity_cases": len(identity_cases),
        "max_relative_error": report["maximum_identity_relative_error"],
        "integer_reference_cases": len(integer_errors),
        "finite_configuration_cases": len(finite_cases),
        "spatial_cap_series_cases": sic_cap_checks["spatial_series_case_count"],
        "max_spatial_relative_error": sic_cap_checks["maximum_spatial_series_relative_error"],
        "all_predecessor_stage_checks": sic_cap_checks["all_predecessor_dominance"]["stage_checks"],
        "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
