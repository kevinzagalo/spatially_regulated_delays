"""Reproduce the finite SISO and coherent MRC comparison of Section IV-C.

Run python3 scripts/simulate_cf_delay.py from twc/ with NumPy installed.
The experiment includes all interfering transmissions in a finite planar network.
Power gains have no fading. The random phases are fixed over a slot.
"""
from pathlib import Path
import csv
import json
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SEED, TRIALS, BATCH = 20261217, 20000, 128
SIDE, PITCH, JITTER, TAU = 5, 16., 1., 9.5
BITS, BETA, R0, ETA0 = 1000, 4., 1., .1
N = SIDE**2
CENTERS = np.indices((SIDE, SIDE)).reshape(2, -1).T * PITCH
RX = CENTERS[:, None, :] + np.array([[-3., 0.], [3., 0.]])
IDS = np.arange(N)
STAGES = np.stack([3*IDS, 3*IDS+2], axis=-1)
TARGETS = 3*IDS + 1
NAMES = ("siso", "mrc", "phase_bound")


def samples(size, geometry, phases):
    coords = np.empty((size, N, 3, 2))
    coords[:, :, ::2] = RX + [0., .5]
    draws = geometry.random((size, N, 2))
    angles = 2*np.pi*draws[..., 0]
    unit = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    coords[:, :, 1] = CENTERS + JITTER*np.sqrt(draws[..., 1:])*unit
    return coords, phases.uniform(0., 2*np.pi, size=(size, N, 2, 3*N))


def uses(ratio):
    required = np.ceil(BITS/np.log2(1 + ratio))
    return np.where(ratio >= ETA0, np.maximum(1, required), np.inf)


def simulate(coords, phases):
    """Use the verified three-stage local order and two-stage central order."""
    d = np.linalg.norm(coords.reshape(len(coords), 1, 1, -1, 2) -
                       RX[None, :, :, None, :], axis=-1)
    local_order = np.stack([STAGES, np.broadcast_to(TARGETS[:, None], (N, 2)),
                            STAGES[:, ::-1]], axis=-1)
    near = np.take_along_axis(d, local_order[None], axis=-1)
    assert np.all(np.diff(near, axis=-1) > 0) and np.all(near < TAU)
    assert np.all((d < TAU).sum(axis=-1) == 3)
    power = np.maximum(1., d/R0)**(-BETA)
    local = np.take_along_axis(power, local_order[None], axis=-1)
    outside = np.where(d < TAU, 0., power).sum(axis=-1)
    # Both single receivers attempt all three messages. Every local delay
    # includes all earlier decisions, even if a different receiver served them.
    residual = outside[..., None] + np.stack(
        [local[..., 1]+local[..., 2], local[..., 2], np.zeros_like(outside)], axis=-1)
    prefix = np.maximum.accumulate(uses(local/residual), axis=-1)
    # Align local message orders on the two receivers before taking the minimum.
    siso = np.minimum(prefix[:, :, 0, :], prefix[:, :, 1, ::-1]).max(axis=(1, 2))
    # At stage one w- and w+ each have one serving receiver. At stage two
    # each branch removes only its own predecessor before combining x.
    first = prefix[..., 0].max(axis=(1, 2))
    h = np.sqrt(power)*np.exp(1j*phases)
    target = np.take_along_axis(h, TARGETS[None, :, None, None], axis=-1)
    S = local[..., 1].sum(axis=-1)
    g = np.where(d > near[..., 1:2], h, 0.)
    # Sum complex amplitudes for each interferer before squaring.
    quadratic = np.sum(np.abs((np.conj(target)*g).sum(axis=2))**2, axis=-1)
    upper = np.sum((np.abs(target)*np.abs(g)).sum(axis=2)**2, axis=-1)
    assert np.all(quadratic <= upper*(1 + 1e-12))
    mrc = np.maximum(first, uses(S*S/quadratic).max(axis=1))
    bound = np.maximum(first, uses(S*S/upper).max(axis=1))
    assert np.all(mrc <= bound)
    return np.stack((siso, mrc, bound), axis=-1)


def main():
    geometry, phases = [np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(2)]
    data = np.concatenate([simulate(*samples(min(BATCH, TRIALS-i), geometry, phases))
                           for i in range(0, TRIALS, BATCH)])
    if not np.all(np.isfinite(data)):
        raise ValueError("There are threshold failures. Report them before using a finite support.")
    data = data.astype(int)
    out = ROOT/'simulations'/'cf_delay'
    out.mkdir(exist_ok=True, parents=True)
    np.savetxt(out/'network_delays.csv', data, delimiter=',', fmt='%d',
               header=','.join(NAMES), comments='')
    grid = np.arange(data.min()-1, data.max()+2)
    cdf = np.array([np.searchsorted(np.sort(a), grid, side='right')/TRIALS for a in data.T]).T
    assert np.all(cdf[:, 2] <= cdf[:, 1])
    with (ROOT/'figures'/'cf_delay.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('T', *NAMES))
        writer.writerows((int(t), *row) for t, row in zip(grid, cdf))
    quantiles = [.05, .5, .95, .99]
    stats = {k:dict(minimum=int(x.min()), maximum=int(x.max()),
                    mean=float(x.mean()), quantiles=np.quantile(x, quantiles,
                    method='inverted_cdf').tolist()) for k, x in zip(NAMES, data.T)}
    summary = dict(seed=SEED, deployments=TRIALS, numpy_version=np.__version__,
                   groups=[SIDE, SIDE], pitch_m=PITCH, central_displacement_m=JITTER,
                   tau_m=TAU, r0_m=R0, beta=BETA, bits=BITS, eta0_linear=ETA0,
                   noise=0, amplitude_fading=False, phase="iid uniform [0,2pi), fixed in slot",
                   boundary="finite planar array, no wraparound or external transmitters",
                   trials_paired=True, receivers=2*N, transmitters=3*N,
                   quantile_levels=quantiles, network_span_channel_uses=stats,
                   mrc_strictly_faster_fraction=float(np.mean(data[:,1]<data[:,0])),
                   threshold_failures=0)
    (out/'report.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
