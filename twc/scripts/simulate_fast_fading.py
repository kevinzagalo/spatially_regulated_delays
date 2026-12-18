#!/usr/bin/env python3
"""Fig. 4. Paired first passage times for four transmitters under fast fading.

Run with Python and NumPy from twc/. --samples-only produces the raw
data, --plot-only rebuilds the plotted grids from those data. The default
runs both. All ratios in the computation are linear.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "simulations/fast_fading"
BITS = np.array([10, 20, 50, 100, 200, 500, 1000])
NOISE = (0.1, 0.001, 0.00001)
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


def batch(rng, size):
    # Rows are the virtual first-passage times of all four messages.
    # No SIC uses every other stream as interference at every channel use.
    sums = np.zeros((len(NOISE), 2, 4, size))
    times = np.zeros((*sums.shape, len(BITS)), dtype=np.int64)
    offset = 0
    active = np.ones((len(NOISE), 2),dtype=bool)
    while active.any():
        powers = rng.exponential(size=(4, size, CHUNK)) * LOSS[:, None, None]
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


def simulate():
    OUT.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(SEED)
    parts = []
    for start in range(0, TRIALS, BATCH):
        n = min(TRIALS-start,BATCH)
        parts.append(batch(rng, n))
        if (start+n)%1000 == 0 or start+n==TRIALS:
            print(f"{start+n} independent fading trajectories",flush=True)
    data = np.concatenate(parts,axis=3)
    np.savez_compressed(OUT / 'virtual_times.npz', times=data, gamma0=NOISE, bits=BITS,
                        eta0=GATE, coordinates=XY, losses=LOSS, seed=SEED, trials=TRIALS,
                        chunk=CHUNK, batch=BATCH, modes=['sic','no_sic'])
    return data


def completion_cdf(i, times):
    """CDF of the time to decode all four 10-bit messages."""
    from fast_fading_bounds import cdf_bounds, spans
    noise = NOISE[i]
    db = round(-10*np.log10(noise))
    deadlines = np.arange(500,1021) if i == 0 else np.arange(0,161)
    assert deadlines[0] < times.min() <= times.max() <= deadlines[-1]
    known, uniform = cdf_bounds(noise, 10, deadlines)
    alt = cdf_bounds(noise, 10, deadlines, intervals=2048, check=True)
    for y, high, q in zip((known,uniform), alt, spans(noise,10)):
        assert np.all(np.diff(y) >= 0) and np.all(y <= high+1.e-11)
        assert np.max(np.abs(y-high)) < 1.e-7
        assert deadlines[np.searchsorted(y, .99)] == q
    ordered = np.sort(times, axis=1)
    sic, plain = [np.searchsorted(row, deadlines, side="right")/TRIALS for row in ordered]
    with (ROOT / 'figures'/f'fast_completion_{db}dB.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['x','sic','no_sic','geometry','spatial'])
        writer.writerows(zip(deadlines, sic, plain, np.round(known,10), np.round(uniform,10)))
    print(f'-{db} dB, completion medians and 99% spans with/without SIC (m=10):',
          ordered[:,[TRIALS//2-1,99*TRIALS//100-1]].tolist())


def export(data):
    from fast_fading_bounds import spans
    assert data.shape == (3,2,4,TRIALS,len(BITS))
    per_run = data.max(axis=2)
    summary = []
    for i, noise in enumerate(NOISE):
        db = round(-10*np.log10(noise))
        completion_cdf(i, per_run[i,:,:,0])
        with (ROOT / 'figures'/f'fast_delay_{db}dB.csv').open('w',newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['bits','sic','no_sic','geometry','spatial'])
            for k, bits in enumerate(BITS):
                # Smallest integer span attained by at least 99% of the trials.
                sic, plain = np.sort(per_run[i,:,:,k],axis=1)[:,99*TRIALS//100-1]
                known, spatial = spans(noise,int(bits))
                writer.writerow([bits,sic,plain,known,spatial])
                summary.append(dict(gamma0=noise,bits=int(bits),sic=int(sic),no_sic=int(plain),
                                    geometry=int(known),spatial=int(spatial),
                                    earlier_stage_controls=int(np.sum(data[i,0,3,:,k]<per_run[i,0,:,k]))))
    report=dict(trials=TRIALS,seed=SEED,eta0=GATE,losses=LOSS.tolist(),numpy=np.__version__,
                quantile=.99,statistics=summary)
    (OUT/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(*summary,sep='\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--samples-only',action='store_true')
    action.add_argument('--plot-only',action='store_true')
    args=parser.parse_args()
    if args.plot_only:
        with np.load(OUT/'virtual_times.npz') as raw:
            assert raw['seed']==SEED and raw['eta0']==GATE and raw['trials']==TRIALS
            assert np.array_equal(raw['bits'],BITS) and np.array_equal(raw['gamma0'],NOISE)
            data = raw['times']
    else:
        data = simulate()
    if not args.samples_only:
        export(data)
