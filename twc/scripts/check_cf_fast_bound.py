"""Numerical checks of (56) and (58) with unequal gains and shared interferers.

Run with NumPy. These Monte Carlo tests are diagnostics for the proof, not
confidence guarantees. Geometry is held fixed and the largest mean residual
power over receivers is used in place of its spatial upper bound.
"""
import numpy as np


def main():
    rng = np.random.default_rng(2026121804)
    signal = np.array([.92, .37, .11])
    # Each column is one interferer. Zero denotes a cancelled link.
    residual = np.array([[.26, .14, 0, .05],
                         [.16, 0, .04, 0],
                         [.018, 0, .02, .025]])
    trials = 180000
    thresholds = (.025, .05, .1, .2, .4, .7, 1., 1.5, 2., 3., 5., 8., 12.)
    checks = 0
    for receivers in (1, 2, 3):
        for shape in (.5, 1., 2.):
            c = min(1., shape)
            h = rng.gamma(shape, 1/shape, size=(trials, receivers)) * signal[:receivers]
            S = h.sum(axis=1)
            g = rng.gamma(shape, 1/shape, size=(trials, receivers, 4)) * residual[:receivers]
            # Conditional on the desired phases, relative phases are iid uniform.
            projected = np.sqrt(g*h[:, :, None]) * np.exp(2j*np.pi*rng.random(g.shape))
            interference = (np.abs(projected.sum(axis=1))**2).sum(axis=1)/S
            for noise in (0., .07):
                J = noise + residual[:receivers].sum(axis=1).max()
                Z = noise + interference
                assert Z.mean() <= 1.02*J
                assert np.exp(c*Z/(2*J)).mean() <= 2.02
                for t in thresholds:
                    failure = (S/Z < t)
                    upper = np.minimum(1, np.minimum(t*J/S, 2*np.exp(-c*S/(2*t*J))))
                    product = 2*np.prod((1+c*signal[:receivers]/(2*shape*t*J))**(-shape))
                    gap = upper - failure
                    assert gap.mean() >= -6*gap.std()/np.sqrt(trials)
                    assert upper.mean() <= product + 6*upper.std()/np.sqrt(trials)
                    checks += 1
    print(f'{checks} checks passed for the one-use outage bounds.')


if __name__ == '__main__':
    main()
