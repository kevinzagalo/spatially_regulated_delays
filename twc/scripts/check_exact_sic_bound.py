#!/usr/bin/env python3
"""Numerical checks of exact SIC transforms and sharp radial count envelopes.

Requires NumPy only. Numerical integration and floating point tail brackets are
checks, not interval-arithmetic certificates. The earlier cap/Gamma checker is
imported for independent comparators and the unchanged Gamma identity.
"""
import json
import math
from pathlib import Path

import numpy as np
import check_gamma_bound as old

ROOT = Path(__file__).resolve().parents[1]
NODES, WEIGHTS = np.polynomial.legendre.leggauss(96)
UNODES, UWEIGHTS = (NODES + 1) / 2, WEIGHTS / 2
SMALL_NODES, SMALL_WEIGHTS = np.polynomial.legendre.leggauss(24)
SMALL_NODES, SMALL_WEIGHTS = (SMALL_NODES + 1) / 2, SMALL_WEIGHTS / 2


def truncated_log(z, p, ell):
    """Exact Exp(1) cutoff factor, with cancellation-free near-zero branch."""
    arr = np.asarray(ell, dtype=float)
    shape = arr.shape
    ell = arr.reshape(-1)
    a, t = z * ell, p / ell
    increment = np.empty_like(ell)
    small = t < 0.5
    if np.any(small):
        tt = t[small, None]
        increment[small] = tt[:, 0] * np.dot(
            np.exp(-tt * SMALL_NODES) * np.expm1(z * p * SMALL_NODES),
            SMALL_WEIGHTS,
        )
    if np.any(~small):
        aa, tt = a[~small], t[~small]
        gap = 1 - aa
        cap = np.empty_like(aa)
        regular = np.abs(gap) > 1e-12
        cap[regular] = aa[regular] * (-np.expm1(-gap[regular] * tt[regular])) / gap[regular]
        cap[~regular] = aa[~regular] * tt[~regular]
        increment[~small] = cap - np.expm1(z * p) * np.exp(-tt)
    assert np.all(increment >= -1e-12), (z, p, increment.min())
    return np.log1p(np.maximum(increment, 0)).reshape(shape)


def cap_log(z, p, ell):
    arr = np.asarray(ell, dtype=float)
    a, t = z * arr, p / arr
    gap = 1 - a
    with np.errstate(divide='ignore', invalid='ignore'):
        increment = a * (-np.expm1(-gap * t)) / gap
    increment = np.where(np.abs(gap) <= 1e-12, a * t, increment)
    return np.log1p(increment)


def independent_log(z, p, ell):
    """Integrate expm1(z*ell*h) exp(-h), resolving both endpoints."""
    a, t = z * ell, p / ell
    if a < 1 and (1 - a) * t > 100:
        # Beyond this cutoff the missing positive tail is exponentially tiny.
        endpoint = min(t, 100 / (1 - a))
    else:
        endpoint = t
    edges = sorted(set([0.0, endpoint] + [v for v in [0.01, .1, .5, 1, 2, 5, 10, 20, 50, 100]
                                        if v < endpoint]))
    value = sum(old.quadrature(lambda h: np.expm1(a * h) * np.exp(-h), lo, hi)
                for lo, hi in zip(edges[:-1], edges[1:]))
    return math.log1p(value)


def peak_t(z, p):
    b = z * p
    target = -math.expm1(-b) / b
    def moment(v):
        if abs(v) < 1e-3:
            term, result = .5, .5
            for k in range(1, 12):
                term *= v / (k + 2)
                result += term
            return result
        return (math.expm1(v) - v) / (v * v)
    lo, hi = 0.0, 2.0
    assert moment(lo - b) < target < moment(hi - b)
    for _ in range(70):
        mid = (lo + hi) / 2
        if moment(mid - b) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def ell_at(r, C, beta):
    return np.maximum(1.0, C * np.asarray(r, dtype=float)) ** (-beta)


def inverse_count(n, sigma, rho, nu):
    n = np.asarray(n, dtype=float)
    delta = np.maximum(0, n - sigma)
    if nu:
        return 2 * delta / (rho + np.sqrt(rho * rho + 4 * nu * delta)) if rho else np.sqrt(delta / nu)
    if rho:
        return delta / rho
    return np.where(delta == 0, 0.0, np.inf)


def tail_integral(kernel, r, rho, nu, C, beta):
    """Integral from r to infinity of (rho+2nu*u)*kernel(ell(u)) du."""
    assert r >= 1 / C
    ell_max = (C * r) ** (-beta)
    value = 0.0
    for j, weight in [(1, rho), (2, 2 * nu)]:
        if not weight:
            continue
        q = j / beta
        ell = ell_max * UNODES ** (1 / (1 - q))
        integral = float(np.dot(UWEIGHTS, kernel(ell) / ell))
        value += weight * ell_max ** (1 - q) * integral / (beta * (1 - q) * C ** j)
    return value


def count_bound(z, p, parameters, cap=False, terms=2048, target_radius=None):
    sigma, rho, nu, C, beta = [parameters[k] for k in ['sigma', 'rho', 'nu', 'C', 'beta']]
    if z == 0 or p == 0:
        return dict(lower=0.0, upper=0.0, width=0.0, partial=0.0, terms=0,
                    peak_radius=1 / C, target_slot=None)
    peak_ell = 1.0 if cap else min(1.0, p / peak_t(z, p))
    peak_radius = peak_ell ** (-1 / beta) / C
    base_kernel = (lambda ell: cap_log(z, p, ell)) if cap else (lambda ell: truncated_log(z, p, ell))
    kernel = lambda ell: base_kernel(np.minimum(ell, peak_ell))
    if rho == nu == 0:
        count = int(math.floor(sigma))
        value = count * float(kernel(1.0))
        subtraction = float(kernel(1.0)) if target_radius is not None else 0.0
        return dict(lower=value-subtraction, upper=value-subtraction, width=0.0,
                    partial=value-subtraction, terms=count, peak_radius=peak_radius,
                    target_slot=count if target_radius is not None else None)
    n = max(terms, math.ceil(sigma + rho * peak_radius + nu * peak_radius ** 2) + 20)
    radii = inverse_count(np.arange(1, n + 1), sigma, rho, nu)
    partial = float(np.sum(kernel(ell_at(radii, C, beta))))
    lower_radius = float(inverse_count(n + 1, sigma, rho, nu))
    upper_radius = float(inverse_count(n, sigma, rho, nu))
    lower_tail = tail_integral(base_kernel, lower_radius, rho, nu, C, beta)
    upper_tail = tail_integral(base_kernel, upper_radius, rho, nu, C, beta)
    subtraction, slot = 0.0, None
    if target_radius is not None:
        slot = math.floor(sigma + rho * target_radius + nu * target_radius ** 2 + 1e-13)
        assert slot >= 1
        slot_radius = float(inverse_count(slot, sigma, rho, nu))
        subtraction = float(kernel(ell_at(slot_radius, C, beta)))
    lower, upper = partial + lower_tail - subtraction, partial + upper_tail - subtraction
    assert 0 <= upper-lower <= float(kernel(ell_at(upper_radius, C, beta))) * (1 + 1e-7)
    return dict(lower=lower, upper=upper, width=upper-lower, partial=partial-subtraction,
                lower_tail=lower_tail, upper_tail=upper_tail, terms=n,
                peak_radius=peak_radius, target_slot=slot)


def continuous_bound(z, p, par):
    peak_ell = min(1.0, p / peak_t(z, p))
    radius = peak_ell ** (-1 / par['beta']) / par['C']
    height = float(truncated_log(z, p, peak_ell))
    return ((par['sigma'] + par['rho'] * radius + par['nu'] * radius ** 2) * height
            + tail_integral(lambda ell: truncated_log(z, p, ell), radius,
                            par['rho'], par['nu'], par['C'], par['beta']))


def uncapped_count_bound(z, par, target_radius=None, terms=4096):
    """Independent no-cutoff LOG-transform limit, rather than the old A."""
    assert 0 < z < 1
    sigma, rho, nu, C, beta = [par[k] for k in ['sigma', 'rho', 'nu', 'C', 'beta']]
    kernel = lambda ell: -np.log1p(-z * ell)
    if rho == nu == 0:
        value = (math.floor(sigma) - (target_radius is not None)) * float(kernel(1.0))
        return dict(lower=value, upper=value, width=0.0)
    n = max(terms, math.ceil(sigma + rho / C + nu / C ** 2) + 20)
    radii = inverse_count(np.arange(1, n + 1), sigma, rho, nu)
    partial = float(np.sum(kernel(ell_at(radii, C, beta))))
    subtraction = 0.0
    if target_radius is not None:
        slot = math.floor(sigma + rho * target_radius + nu * target_radius ** 2)
        slot_radius = float(inverse_count(slot, sigma, rho, nu))
        subtraction = float(kernel(ell_at(slot_radius, C, beta)))
    lower = partial + tail_integral(kernel, float(inverse_count(n + 1, sigma, rho, nu)),
                                    rho, nu, C, beta) - subtraction
    upper = partial + tail_integral(kernel, float(inverse_count(n, sigma, rho, nu)),
                                    rho, nu, C, beta) - subtraction
    return dict(lower=lower, upper=upper, width=upper - lower)


def direct_rate_integral(a, p, gamma0, grid, exponents):
    """Integrate the pointwise optimum over the sampled grid including z=0."""
    q = (1 + p / gamma0) ** (-a)
    grid = np.r_[0., grid][:, None]
    exponents = np.r_[0., exponents][:, None]
    def integrand(t):
        threshold = np.expm1(-np.log(t) / a)
        logarithm = np.min(exponents + grid * gamma0 - grid * p / threshold,
                           axis=0)
        return np.exp(logarithm)
    return q + old.quadrature(integrand, q, 1.0, logarithmic=True)


def two_transmitter_stage_union_cases():
    """Exact two-power SIC outage versus cap and stagewise Chernoff union.

    The other received power Q has exponential mean ell. The target-failure
    interval and the stronger-predecessor-failure interval are disjoint.
    No geometry relaxation or simulation is needed for this comparison.
    """
    gamma0 = .1
    grid = np.r_[0., np.geomspace(1e-5, 100.0, 400)]
    cases = []
    for ell in [.1, 1.0]:
        for p in [.1, .3, 1.0, 3.0]:
            for threshold in [.2, .7, 1.2, 2.0, 5.0]:
                if p < threshold * gamma0:
                    continue
                lower = max(0.0, p / threshold - gamma0)
                predecessor_upper = threshold * (p + gamma0)
                target_failure = (math.exp(-lower / ell) - math.exp(-p / ell)
                                  if lower < p else 0.0)
                predecessor_failure = max(0.0, math.exp(-p / ell)
                                           - math.exp(-predecessor_upper / ell))
                exact = target_failure + predecessor_failure
                target_log_bounds = [float(truncated_log(float(z), p, ell)) - z * lower
                                     for z in grid]
                cap_log_bounds = [float(cap_log(float(z), p, ell)) - z * lower
                                  for z in grid]
                target_bound = math.exp(min(target_log_bounds))
                cap_bound = math.exp(min(cap_log_bounds))
                z = float(grid[-1])
                # The exponent is linear in z. Its minimum occurs at
                # the largest sampled z for negative slope and at zero otherwise.
                if predecessor_upper > p:
                    predecessor_bound = (predecessor_failure
                                         + math.exp(-predecessor_upper / ell)
                                         / (1 + z * ell / threshold))
                else:
                    predecessor_bound = (math.exp(z * (p + gamma0 - p / threshold)
                                                   - p / ell)
                                         / (1 + z * ell / threshold))
                union_bound = target_bound + predecessor_bound
                combined_bound = min(cap_bound, union_bound)
                assert target_failure <= target_bound + 2e-12
                assert predecessor_failure <= predecessor_bound + 2e-12
                assert exact <= combined_bound + 2e-12 <= 1.0 + 2e-12
                # Independent deterministic interval identity: on a dense Q
                # grid, success means both the target and any predecessor pass.
                q_grid = np.geomspace(1e-7, max(30 * ell, 10 * p), 400)
                target_sinr = p / (gamma0 + np.where(q_grid < p, q_grid, 0.0))
                predecessor_sinr = q_grid / (p + gamma0)
                stages_fail = ((target_sinr < threshold)
                               | ((q_grid > p) & (predecessor_sinr < threshold)))
                interval_fail = (((q_grid > lower) & (q_grid < p))
                                 | ((q_grid > p) & (q_grid < predecessor_upper)))
                assert np.array_equal(stages_fail, interval_fail)
                cases.append(dict(p=p,other_mean_received_power=ell,gamma0=gamma0,
                                  decoding_threshold=threshold,
                                  exact_target_failure=target_failure,
                                  exact_predecessor_failure=predecessor_failure,
                                  exact_actual_delay_failure=exact,
                                  target_chernoff_bound=target_bound,
                                  integrated_predecessor_chernoff_bound=predecessor_bound,
                                  cap_chernoff_bound=cap_bound,
                                  stage_union_bound=union_bound,
                                  combined_bound=combined_bound,
                                  improvement_over_cap=cap_bound-combined_bound))
    assert any(c['improvement_over_cap'] > 1e-4 and c['exact_actual_delay_failure'] > 1e-4
               for c in cases)
    return cases


def tail_identity_cases():
    """Compare independent density and survival-function integrals.

    The truncated power has an atom at zero from cancelled users, even
    though each tested fading law is nonatomic. The density-side formulas
    retain that atom. Uniform support boundaries are explicit quadrature
    breakpoints, so no quadrature interval crosses its density discontinuity.
    """
    laws = [
        ('exponential_mean_1', lambda h: np.exp(-h),
         lambda h: np.exp(-h), math.inf),
        ('uniform_0_2', lambda h: np.full_like(h, .5),
         lambda h: np.maximum(0., 1 - h / 2), 2.),
        ('gamma_shape_2_rate_1', lambda h: h * np.exp(-h),
         lambda h: (1 + h) * np.exp(-h), math.inf),
    ]
    cases = []
    for name, density, survival, support in laws:
        for ell in [.1, .5, 1.]:
            for p in [.05, .5, 3.]:
                cutoff = p / ell
                density_endpoint = min(cutoff, support)
                tail_edges = sorted(set([0., p, min(p, support * ell)]))
                q_cutoff = float(survival(np.asarray(cutoff)))

                def tail_integral_local(func):
                    return sum(old.quadrature(func, left, right)
                               for left, right in zip(tail_edges[:-1], tail_edges[1:]))

                for z in [0., .05, .7, 2.]:
                    # Density-side exact MGF increment: the cancelled mass
                    # contributes factor one and hence zero to this increment.
                    density_increment = old.quadrature(
                        lambda h: np.expm1(z * ell * h) * density(h),
                        0., density_endpoint)
                    tail_increment = z * tail_integral_local(
                        lambda u: np.exp(z * u)
                        * (survival(u / ell) - q_cutoff))
                    mgf_error = abs(density_increment - tail_increment) / max(
                        abs(density_increment), abs(tail_increment), 1e-15)
                    assert mgf_error < 2e-10, (name, z, p, ell, mgf_error)

                    # Independently evaluate the capped transform through its
                    # survival function, then subtract the exact SIC correction.
                    cap_increment = z * tail_integral_local(
                        lambda u: np.exp(z * u) * survival(u / ell))
                    correction = math.expm1(z * p) * q_cutoff
                    correction_error = abs(cap_increment - density_increment - correction) / max(
                        abs(cap_increment), abs(density_increment), abs(correction), 1e-15)
                    assert correction_error < 2e-10, (name, z, p, ell, correction_error)

                    # User's Laplace-tail identity. Compute 1-E[e^-gamma Y]
                    # as a density integral to avoid subtracting nearly equal
                    # numbers when the residual power is usually zero.
                    gamma = z if z > 0 else .05
                    laplace_loss = old.quadrature(
                        lambda h: -np.expm1(-gamma * ell * h) * density(h),
                        0., density_endpoint)
                    laplace_tail = tail_integral_local(
                        lambda u: np.exp(-gamma * u)
                        * (survival(u / ell) - q_cutoff))
                    laplace_error = abs(laplace_tail - laplace_loss / gamma) / max(
                        abs(laplace_tail), abs(laplace_loss / gamma), 1e-15)
                    assert laplace_error < 2e-10, (name, gamma, p, ell, laplace_error)
                    cases.append(dict(
                        fading_law=name, ell=ell, p=p, z=z, gamma=gamma,
                        density_MGF=1 + density_increment,
                        tail_difference_MGF=1 + tail_increment,
                        MGF_increment_relative_error=mgf_error,
                        capped_MGF=1 + cap_increment,
                        explicit_SIC_correction=correction,
                        cap_correction_scaled_error=correction_error,
                        density_Laplace_transform=1 - laplace_loss,
                        weighted_tail_integral=laplace_tail,
                        one_minus_Laplace_over_gamma=laplace_loss / gamma,
                        Laplace_identity_relative_error=laplace_error,
                    ))
    return cases


def main():
    kernel_cases = []
    peak_cases = []
    for z in [.01, .2, .7, 1.0, 2.0, 5.0]:
        for p in [.001, .03, .3, 2.0, 20.0]:
            for ell in [1.0, .7, .1, .001]:
                computed = float(truncated_log(z, p, ell))
                independent = independent_log(z, p, ell)
                error = abs(computed-independent) / max(independent, 1e-300)
                assert error < 2e-10, (z, p, ell, computed, independent, error)
                kernel_cases.append(dict(z=z, p=p, ell=ell, value=computed, relative_error=error))
            root = peak_t(z, p)
            # Independent numerical derivative condition and sampled envelope.
            b = z*p
            lhs = float(np.dot(UWEIGHTS, UNODES*np.exp((root-b)*(1-UNODES))))
            rhs = -math.expm1(-b)/b
            assert abs(lhs-rhs) < 2e-13
            ell_peak = min(1.0, p/root)
            ells = np.geomspace(1.0, 1e-7, 1200)
            raw = truncated_log(z,p,ells)
            envelope = truncated_log(z,p,np.minimum(ells,ell_peak))
            assert np.all(raw <= envelope+1e-11)
            assert np.all(np.diff(envelope) <= 1e-11)
            peak_cases.append(dict(z=z,p=p,peak_t=root,peak_ell=ell_peak,
                                   maximum_derivative_residual=abs(lhs-rhs)))

    spatial_cases, sharpness_cases = [], []
    settings = [dict(sigma=1.7,rho=.4,nu=.2,C=.7,beta=2.6),
                dict(sigma=2.0,rho=1.0,nu=.25,C=1.0,beta=4.0),
                dict(sigma=1.0,rho=.1,nu=.02,C=2.0,beta=7.0)]
    for par in settings:
        for z in [.2,.7,1.0,2.0,5.0]:
            for p in [.03,.3,2.0,20.0]:
                bound=count_bound(z,p,par)
                continuous=continuous_bound(z,p,par)
                assert bound['upper'] <= continuous+2e-8*max(1,continuous)
                previous=None
                if z<1:
                    previous=old.cap_exponent_quadrature(z,p,**par)
                    assert continuous <= previous+2e-8*max(1,previous)
                # Radial allocation near the relaxed optimum. Distinct angles
                # realize equal radii without coincident transmitters.
                sigma,rho,nu,C,beta=[par[k] for k in ['sigma','rho','nu','C','beta']]
                count=min(bound['terms'],2048)
                slots=inverse_count(np.arange(1,count+1),sigma,rho,nu)
                target_radius=max(1/C,float(inverse_count(2,sigma,rho,nu)))+.01
                target_slot=math.floor(sigma+rho*target_radius+nu*target_radius**2)
                assert target_slot <= count
                adversarial=np.maximum(slots,bound['peak_radius'])
                adversarial[target_slot-1]=target_radius
                ordered=np.sort(adversarial)
                assert np.all(np.arange(1,count+1) <= sigma+rho*ordered+nu*ordered**2+1e-10)
                other=np.delete(adversarial,target_slot-1)
                exact=float(np.sum(truncated_log(z,p,ell_at(other,C,beta))))
                corrected=count_bound(z,p,par,target_radius=target_radius)
                assert exact <= corrected['upper']+1e-10
                assert corrected['upper'] <= bound['upper']+1e-12
                # Attainment of each retained finite slot's supremum.
                theoretical=float(np.sum(truncated_log(z,p,np.minimum(ell_at(slots,C,beta),min(1,p/peak_t(z,p))))))
                theoretical-=float(truncated_log(z,p,min(float(ell_at(slots[target_slot-1],C,beta)),min(1,p/peak_t(z,p)))))
                assert abs(theoretical-exact) <= 2e-10*max(1,exact)
                spatial_cases.append(dict(parameters=par,z=z,p=p,count=bound,
                                          target_radius=target_radius,target_corrected=corrected,
                                          finite_exact_log_MGF=exact,continuous_majorant=continuous,
                                          previous_cap_exponent=previous))
                sharpness_cases.append(dict(parameters=par,z=z,p=p,point_count=count,
                                            finite_supremum=theoretical,realized=exact,
                                            infinite_upper_gap=corrected['upper']-exact))
    # Independent truncation increase checks for numerical tail-bracket stability.
    tail_checks=[]
    for par in settings:
        for z,p in [(0.2,.03),(1.,.3),(5.,2.)]:
            coarse=count_bound(z,p,par,terms=1024)
            fine=count_bound(z,p,par,terms=4096)
            assert coarse['lower'] <= fine['lower']+1e-9
            assert fine['upper'] <= coarse['upper']+1e-9
            tail_checks.append(dict(parameters=par,z=z,p=p,coarse=coarse,fine=fine))

    gamma_cases=[]
    par=dict(sigma=2.,rho=0.,nu=0.,C=1.,beta=4.)
    grid=np.unique(np.r_[np.geomspace(1e-4,.95,160),1.,2.,5.])
    gamma0=.1
    for a in [.5,1.,2.7]:
        for p in [.3,2.,6.,20.]:
            q=(1+p/gamma0)**(-a)
            transform=old.quadrature(lambda h:np.exp(-h)*(1+p/(h+gamma0))**(-a),0.,p)+math.exp(-p)*q
            exact_candidates=[]; corrected_candidates=[]; old_candidates=[]; shared_candidates=[]
            exponents=[]; corrected_exponents=[]
            for z in grid:
                exponent=count_bound(float(z),p,par)['upper']
                corrected=count_bound(float(z),p,par,target_radius=.5)['upper']
                exponents.append(exponent)
                corrected_exponents.append(corrected)
                integral=old.gamma_integral(a,p/gamma0,float(z)*p)
                exact_candidates.append(q+math.exp(exponent+z*gamma0)*integral)
                corrected_candidates.append(q+math.exp(corrected+z*gamma0)*integral)
                if z<1:
                    shared_candidates.append(exact_candidates[-1])
                    old_exponent=2*float(old.rayleigh_cap_increment(z,p,1.))
                    old_candidates.append(q+math.exp(old_exponent+z*gamma0)*integral)
            new, target = min(exact_candidates), min(corrected_candidates)
            prior, shared = min(old_candidates), min(shared_candidates)
            assert transform <= target+2e-10 <= new+2e-10 <= shared+2e-10 <= prior+2e-10
            direct=direct_rate_integral(a,p,gamma0,grid,exponents)
            corrected_direct=direct_rate_integral(a,p,gamma0,grid,corrected_exponents)
            assert transform <= corrected_direct+2e-10 <= target+2e-10
            assert corrected_direct <= direct+2e-10 <= new+2e-10
            gamma_cases.append(dict(theta_over_ln2=a,p=p,actual_rate_transform=transform,
                                    direct_optimized_integral=direct,
                                    target_corrected_direct_integral=corrected_direct,
                                    target_corrected_gamma_bound=target,exact_gamma_bound_all_z=new,
                                    exact_gamma_bound_shared_old_domain=shared,previous_cap_gamma_bound=prior,
                                    improvement=prior-new))
    assert any(c['improvement']>1e-4 for c in gamma_cases)

    limit_cases=[]
    for par in [dict(sigma=2.,rho=0.,nu=0.,C=1.,beta=4.),settings[1]]:
        for z in [.2,.7]:
            for target_radius in [None,.5]:
                zero=count_bound(z,0.,par,target_radius=target_radius)
                zero_transform=count_bound(0.,2.,par,target_radius=target_radius)
                assert zero['upper']==zero_transform['upper']==0
                p_grid=[1e-10,1e-6,.03,.3,2.,20.,200.]
                values=[count_bound(z,p,par,terms=4096,target_radius=target_radius)
                        for p in p_grid]
                uncapped=uncapped_count_bound(z,par,target_radius=target_radius)
                assert values[0]['upper'] < 1e-4*uncapped['upper']
                assert np.all(np.diff([v['upper'] for v in values]) >= -1e-10)
                assert abs(values[-1]['upper']-uncapped['upper']) < 2e-11*max(1,uncapped['upper'])
                old_A=old.full_exponent_series(z,**par)
                assert uncapped['upper'] < old_A
                limit_cases.append(dict(parameters=par,z=z,target_radius=target_radius,
                                        exponent_at_p_zero=zero['upper'],exponent_at_z_zero=zero_transform['upper'],
                                        p_grid=p_grid,count_bounds=values,
                                        uncapped_log_count_limit=uncapped,
                                        old_uncancelled_increment_exponent_A=old_A,
                                        small_p_ratio=values[0]['upper']/uncapped['upper'],
                                        large_p_difference=values[-1]['upper']-uncapped['upper']))

    cap_cases=[]
    par=settings[1]
    p_grid=np.geomspace(.03,30.,11)
    for u in [.01,.3,2.,10.]:
        values=[]
        for p in p_grid:
            z=float(u/p)
            cap=count_bound(z,float(p),par,cap=True,terms=2048)
            values.append(cap['upper'])
            # A finite geometry with minimal slot radii tests the sharp cap sum.
            radii=inverse_count(np.arange(1,101),par['sigma'],par['rho'],par['nu'])
            finite=float(np.sum(cap_log(z,float(p),ell_at(radii,par['C'],par['beta']))))
            assert finite<=cap['upper']+1e-10
            cap_cases.append(dict(u=u,z=z,p=float(p),bound=cap,finite_log_MGF=finite))
        assert np.all(np.diff(values)<=1e-9), (u,values)
    stage_union_cases=two_transmitter_stage_union_cases()
    tail_cases=tail_identity_cases()
    report=dict(status='passed',scope='Numerical spot checks supplement the proof; numerical tail brackets are not rigorous floating point or quadrature certificates.',
                exact_kernel_case_count=len(kernel_cases),maximum_kernel_relative_error=max(c['relative_error'] for c in kernel_cases),
                peak_case_count=len(peak_cases),spatial_case_count=len(spatial_cases),
                maximum_count_tail_bracket_width=max(c['count']['width'] for c in spatial_cases),
                maximum_relative_count_tail_bracket_width=max(c['count']['width']/max(c['count']['upper'],1e-300) for c in spatial_cases),
                all_positive_transform_parameters_tested=sorted(set(c['z'] for c in kernel_cases)),
                kernel_cases=kernel_cases,peak_cases=peak_cases,spatial_cases=spatial_cases,
                adversarial_radial_sharpness_cases=sharpness_cases,tail_refinement_checks=tail_checks,
                gamma_comparisons=gamma_cases,
                gamma_optimization='Sampled common z grid; old-domain comparisons use identical z<1 candidates; additional z=1,2,5 candidates are checked for the exact bound.',
                direct_rate_integral='The same sampled z grid is optimized pointwise with the endpoint z=0 inside the Chernoff CDF integral; all twelve actual finite rate transforms lie below the corrected direct bound, and direct bounds lie below their respective Gamma bounds.',
                exponent_limit_checks=limit_cases,
                limit_scope='p=0 and z=0 are continuous extensions. For fixed 0<z<1, the large-p limit is the integer-count sum of -log(1-z*ell), with the same target slot removed if specified; it is not the previous increment exponent A.',
                exact_stage_union_checks=stage_union_cases,
                stage_union_scope='Two-transmitter exponential example; exact disjoint failure intervals are compared with a target Chernoff optimization over zero and 400 positive z values and an analytically integrated predecessor Chernoff bound. The minimum with the separate cap-prefix bound is checked against exact actual-delay failure.',
                tail_identity_case_count=len(tail_cases),
                maximum_tail_MGF_increment_relative_error=max(c['MGF_increment_relative_error'] for c in tail_cases),
                maximum_tail_Laplace_relative_error=max(c['Laplace_identity_relative_error'] for c in tail_cases),
                maximum_cap_SIC_correction_scaled_error=max(c['cap_correction_scaled_error'] for c in tail_cases),
                tail_identity_checks=tail_cases,
                tail_identity_scope='Independent density and survival-function quadratures for exponential, uniform, and shape-two Gamma fading; checks the positive truncated MGF, the negative-exponent Laplace-tail identity, and the exact subtraction from the capped-power MGF. The atom at zero caused by cancellation is retained. Relative MGF errors compare increments; cap-subtraction errors are scaled by the participating increments to account for floating-point cancellation.',
                cap_prefix_checks=cap_cases,
                cap_prefix_monotonicity='For fixed u=z*p, count exponent non-increasing on sampled p grid; all z>0 allowed, including z>1.')
    output=ROOT/'exact-sic-validation.json'
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['status','exact_kernel_case_count','maximum_kernel_relative_error','peak_case_count','spatial_case_count','maximum_count_tail_bracket_width','maximum_relative_count_tail_bracket_width']},indent=2))
    print(str(output))

if __name__=='__main__':
    main()
