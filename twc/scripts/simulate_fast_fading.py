#!/usr/bin/env python3
"""Fig. 4. Paired first passage times for four transmitters under fast fading.

Run with Python and NumPy from twc/. --samples-only produces the raw
data, --plot-only rebuilds the plotted grids from those data. The default
runs both. All ratios in the computation are linear.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "simulations/fast_fading"
BITS = np.array([10, 20, 50, 100, 200, 500, 1000])
NOISE = (1.e-2, 1.e-5, 1.e-10)
GATE = 0.01
SEED = 20261218
TRIALS = 10000
BATCH, CHUNK = 100, 512
# Increasing distance, then lexicographic coordinates.
XY = np.array([[-3, 0], [3, 0], [0, -3*np.sqrt(3)], [0, 3*np.sqrt(3)]])
LOSS = np.array([1/81, 1/81, 1/729, 1/729])
assert np.allclose(np.maximum(1., np.linalg.norm(XY, axis=1))**-4, LOSS)
assert np.allclose(np.min([np.linalg.norm(x-y) for j,x in enumerate(XY) for y in XY[j+1:]]),6.)


def update(ratios, total, times, offset):
    """Update virtual decoding times, including the first observation."""
    ratios[ratios < GATE] = 0.
    np.log1p(ratios, out=ratios)
    ratios /= np.log(2.)
    np.cumsum(ratios, axis=2, out=ratios)
    ratios += total[:, :, None]
    last = ratios[:, :, -1]
    # Only scan paths crossing one or more packet sizes in this chunk.
    before = BITS.searchsorted(total, side="right")
    after = BITS.searchsorted(last, side="right")
    for j,k in zip(*np.where(after > before)):
        part = slice(before[j,k], after[j,k])
        times[j,k,part] = offset + 1 + ratios[j,k].searchsorted(BITS[part], side="left")
    total[:] = last


def batch(rng, size, shape):
    # Rows are the virtual first-passage times of all four messages.
    # No SIC uses every other stream as interference at every channel use.
    sums = np.zeros((len(NOISE), 2, 4, size))
    times = np.zeros((*sums.shape, len(BITS)), dtype=np.int64)
    offset = 0
    active = np.ones((len(NOISE), 2),dtype=bool)
    while active.any():
        dims = (4, size, CHUNK)
        h = rng.exponential(size=dims) if shape == 1 else rng.gamma(shape, 1/shape, size=dims)
        powers = h * LOSS[:, None, None]
        residual = np.empty_like(powers)
        residual[3] = 0
        for j in (2,1,0):
            residual[j] = residual[j+1] + powers[j+1]
        uncancelled = residual.copy()
        for j in (1,2,3):
            uncancelled[j] += powers[:j].sum(axis=0)
        for k,g in enumerate(NOISE):
            for mode, interference in enumerate((residual,uncancelled)):
                if active[k,mode]:
                    update(powers/(g+interference), sums[k,mode], times[k,mode], offset)
                    active[k,mode] = np.any(sums[k,mode] < BITS[-1])
        offset += CHUNK
    # Subthreshold signals were discarded only when crediting their own service.
    assert (times > 0).all() and (np.diff(times,axis=-1) >= 0).all()
    assert (times[:,0] <= times[:,1]).all() and (times[:,0,0] == times[:,1,0]).all()
    assert (np.diff(times,axis=0) <= 0).all()
    return times


def archive(shape):
    return OUT / ('virtual_times.npz' if shape == 1 else 'virtual_times_k2.npz')


def nakagami_batch(start):
    # Independent streams reproducible with any number of workers.
    rng = np.random.default_rng([SEED, 2, start//BATCH])
    return batch(rng, min(BATCH, TRIALS-start), 2)


def simulate(shape, jobs=1):
    OUT.mkdir(exist_ok=True, parents=True)
    starts = range(0, TRIALS, BATCH)
    if shape == 1:
        # Use a single seeded stream for the Rayleigh batches.
        rng = np.random.default_rng(SEED)
        parts = [batch(rng, min(BATCH, TRIALS-start), 1) for start in starts]
    elif shape == 2:
        parts = []
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for n, result in enumerate(pool.map(nakagami_batch, starts), 1):
                parts.append(result)
                if n % 10 == 0:
                    print(f'{min(n*BATCH, TRIALS)} Nakagami trajectories', flush=True)
    else:
        raise ValueError('Use shape 1 or 2.')
    data = np.concatenate(parts, axis=3)
    np.savez_compressed(archive(shape), times=data, gamma0=NOISE, bits=BITS,
                        eta0=GATE, coordinates=XY, losses=LOSS, seed=SEED, trials=TRIALS,
                        chunk=CHUNK, batch=BATCH, modes=['sic','no_sic'], kappa=shape)
    return data


def load_samples(shape):
    with np.load(archive(shape)) as raw:
        assert raw['seed']==SEED and raw['eta0']==GATE and raw['trials']==TRIALS
        assert int(raw.get('kappa', 1)) == shape
        assert np.array_equal(raw['bits'],BITS) and np.array_equal(raw['gamma0'],NOISE)
        return raw['times']


def completion_cdf(noise, deadlines, times, shape):
    """CDF of the time to decode all four 10-bit messages."""
    from fast_fading_bounds import INTERVALS, cdf_bounds, spans
    assert deadlines[0] < times.min() <= times.max() <= deadlines[-1]
    known, uniform = cdf_bounds(noise, 10, deadlines, shape=shape)
    alt = cdf_bounds(noise, 10, deadlines, intervals=2*INTERVALS, check=True, shape=shape)
    for y, high, q in zip((known,uniform), alt, spans(noise,10,shape=shape)):
        assert np.all(np.diff(y) >= 0) and np.all(y <= high+1.e-11)
        assert np.max(np.abs(y-high)) < 1.e-7
        assert deadlines[np.searchsorted(y, .99)] == q
    ordered = np.sort(times, axis=1)
    sic, plain = [np.searchsorted(row, deadlines, side="right")/TRIALS for row in ordered]
    return sic, plain, np.round(known,10), np.round(uniform,10)


def export(rayleigh, nakagami):
    from fast_fading_bounds import spans
    data = {1: rayleigh, 2: nakagami}
    assert all(x.shape == (3,2,4,TRIALS,len(BITS)) for x in data.values())
    per_run = {k: x.max(axis=2) for k,x in data.items()}
    keys = ['sic','no_sic','geometry','spatial']
    columns = keys + [name+'_k2' for name in keys]
    summary = []
    for i, noise in enumerate(NOISE):
        db = round(-10*np.log10(noise))
        deadlines = np.arange(0,241) if i == 0 else np.arange(0,161)
        cdfs = [deadlines]
        for k in data:
            cdfs.extend(completion_cdf(noise, deadlines, per_run[k][i,:,:,0], k))
        with (ROOT / 'figures'/f'fast_completion_{db}dB.csv').open('w',newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['x',*columns])
            writer.writerows(zip(*cdfs))
        with (ROOT / 'figures'/f'fast_delay_{db}dB.csv').open('w',newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['bits',*columns])
            for j, bits in enumerate(BITS):
                row = [bits]
                for k, times in data.items():
                    # Smallest integer span attained by at least 99% of the trials.
                    sic, plain = np.sort(per_run[k][i,:,:,j],axis=1)[:,99*TRIALS//100-1]
                    known, spatial = spans(noise,int(bits),shape=k)
                    row.extend([sic,plain,known,spatial])
                    summary.append(dict(kappa=k,gamma0=noise,bits=int(bits),sic=int(sic),no_sic=int(plain),
                                        geometry=int(known),spatial=int(spatial),
                                        earlier_stage_controls=int(np.sum(times[i,0,3,:,j]<per_run[k][i,0,:,j]))))
                writer.writerow(row)
    report=dict(trials_per_shape=TRIALS,seed=SEED,eta0=GATE,losses=LOSS.tolist(),numpy=np.__version__,
                quantile=.99,statistics=summary)
    (OUT/'results.json').write_text(json.dumps(report,indent=2)+chr(10))
    print(*summary,sep=chr(10))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--samples-only',action='store_true')
    action.add_argument('--plot-only',action='store_true')
    parser.add_argument('--shape', type=int, choices=(1,2), help='Only regenerate this shape and load the other archive.')
    parser.add_argument('--jobs', type=int, default=1, help='Parallel jobs for Nakagami sampling.')
    args=parser.parse_args()
    if args.jobs < 1:
        parser.error('jobs must be positive')
    if not args.plot_only:
        for shape in ([args.shape] if args.shape else [1,2]):
            simulate(shape, args.jobs)
    if not args.samples_only:
        export(load_samples(1), load_samples(2))
