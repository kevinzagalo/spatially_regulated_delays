"""Finite SISO and CF-MRC reference, deliberately using explicit SIC stages."""
import math
import numpy as np


def _duration(signal, interference):
    if interference <= 0:
        return 1
    gamma = signal / interference
    return math.inf if gamma < .1 else max(1, math.ceil(1000 / math.log2(1 + gamma)))


def reference(xy, phase):
    """Single realization. Return network times for SISO, MRC, worst-phase MRC.

    xy[g, i, :] has shape (25, 3, 2) and gives coordinates of w-, x, w+.
    phase[g, side, tx] has shape (25, 2, 75), in radians, with transmitters
    flattened in group-major order. Receiver sides are minus then plus.
    The finite plane has no periodic wraparound or external interference.
    """
    xy, phase = np.asarray(xy), np.asarray(phase)
    assert xy.shape == (25, 3, 2) and phase.shape == (25, 2, 75)
    tx = xy.reshape(75, 2)
    rx = xy[:, [0, 2]].reshape(50, 2) - [0., .5]
    dist = np.linalg.norm(rx[:, None] - tx, axis=-1)
    channel = np.exp(1j * phase.reshape(50, 75)) / np.maximum(dist, 1.)**2
    ranks = np.empty_like(dist, dtype=int)
    best = [math.inf] * len(tx)
    for y, row in enumerate(dist):
        order = np.lexsort((tx[:, 1], tx[:, 0], row))
        ranks[y, order] = np.arange(len(tx)) + 1
        finish = 0
        for idx, w in enumerate(order):
            if row[w] >= 9.5:
                break
            power = abs(channel[y, w])**2
            tail = channel[y, order[idx+1:]]
            finish = max(finish, _duration(power, np.vdot(tail, tail).real))
            best[w] = min(best[w], finish)
    groups = []
    level = []
    for w in range(len(tx)):
        candidates = np.flatnonzero(dist[:, w] < 9.5)
        level.append(min(ranks[candidates, w]))
        groups.append(candidates[ranks[candidates, w] == level[-1]])
    finished = {}
    for w in sorted(range(len(tx)), key=level.__getitem__):
        receivers = groups[w]
        h = channel[receivers, w]
        G = np.zeros((len(receivers), len(tx)), dtype=complex)
        parents = set()
        for i, y in enumerate(receivers):
            for v in range(len(tx)):
                if ranks[y, v] < ranks[y, w]:
                    assert level[v] < level[w] and v in finished
                    parents.add(v)
                elif ranks[y, v] > ranks[y, w]:
                    G[i, v] = channel[y, v]
        covariance = G @ G.conj().T
        I = np.vdot(h, covariance @ h).real
        B = abs(h) @ (abs(G) @ abs(G).T) @ abs(h)
        assert I <= B + 1e-13
        power = np.vdot(h, h).real**2
        finished[w] = tuple(max([_duration(power, interference)] +
                               [finished[v][i] for v in parents])
                            for i, interference in enumerate((I, B)))
    return (max(best), *(max(pair[i] for pair in finished.values()) for i in (0, 1)))


def main():
    import simulate_cf_delay as cf
    g, p = [np.random.default_rng(s) for s in np.random.SeedSequence(cf.SEED).spawn(2)]
    xy, phase = cf.samples(128, g, p)
    expected = np.array([reference(x, a) for x, a in zip(xy, phase)])
    observed = cf.simulate(xy, phase)
    np.testing.assert_equal(observed, expected)
    stored = np.loadtxt(cf.ROOT/'simulations'/'cf_delay'/'network_delays.csv',
                        delimiter=',', skiprows=1, max_rows=len(xy))
    np.testing.assert_equal(observed, stored)
    aligned = cf.simulate(xy, phase*0)
    np.testing.assert_equal(observed[:, 2], aligned[:, 1])
    np.testing.assert_equal(observed[:, 0], aligned[:, 0])
    print("Explicit covariance, rank, SISO and phase checks passed for 128 deployments.")


if __name__ == "__main__":
    main()
