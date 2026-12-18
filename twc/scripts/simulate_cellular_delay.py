"""Reproduce Fig. 3, tagged Matérn II transmitter, no fading.

From twc/ run python3 scripts/simulate_cellular_delay.py (NumPy).
Every realization is used at all distances and all three noise ratios.
The parent process is sampled under the Palm law of a retained point,
with a guard for local thinning. Unsuffixed files correspond to −50 dB.
"""
import csv
import json
from pathlib import Path
import math
import numpy as np
from generate_bounds import PARAMETERS, eta, tau, ring_bound

ROOT = Path(__file__).resolve().parents[1]
P = dict(PARAMETERS, eta0=.01)
PANELS = {db: dict(P, gamma0=10.**(db/10)) for db in (-20, -50, -100)}
SEED, TRIALS = 20261218, 2000
LAMBDA, D, R = .02, 2*P['H'], 500.
TAU = {db: tau(p['eta0'], p) for db, p in PANELS.items()}
RADII = {db: np.r_[np.arange(1., edge), edge] for db, edge in TAU.items()}
MAX_TAU = max(TAU.values())
TAIL = ring_bound(R, P)
T = math.ceil(P['m']/math.log2(1+P['eta0']))


def parents(rng, extent):
    """Marked Poisson parents conditional on retaining the origin.

    With a=lambda*pi*D^2, a parent of mark t survives with probability
    exp(-a*t). Thus its conditional mark has density proportional to this
    function on [0,1]. Given t, the other parents are a Poisson process
    outside B(0,D) x [0,t), including higher marks near the tag.
    """
    a = LAMBDA*math.pi*D**2
    t = -math.log1p(rng.random()*math.expm1(-a))/a
    n = rng.poisson(LAMBDA*math.pi*extent**2)
    s2 = rng.random(n)*extent**2
    angle = rng.uniform(0., 2*math.pi, n)
    mark = rng.random(n)
    keep = (s2 >= D**2) | (mark > t)
    s, angle = np.sqrt(s2[keep]), angle[keep]
    return (np.r_[0., s*np.cos(angle)], np.r_[0., s*np.sin(angle)],
            np.r_[t, mark[keep]])


def thin(x, y, mark):
    """Matérn type II. Every smaller-mark parent can exclude a point,
    even if that parent is itself excluded. Test neighboring cells once.
    """
    col, row = np.floor(x/D).astype(int), np.floor(y/D).astype(int)
    stride = int(np.ptp(col)) + 3
    key = (row-row.min()+1)*stride + col-col.min()+1
    order = np.argsort(key, kind='stable')
    cell = key[order]
    end = np.bincount(cell, minlength=cell[-1]+stride+2).cumsum()
    survives = np.ones(len(x), bool)
    ids = np.arange(len(x))
    # For each point, consider later points in its cell and the right
    # cell, then the three neighboring cells in the next row.
    for start, stop in ((ids+1, end[cell+1]),
                        (end[cell+stride-2], end[cell+stride+1])):
        sizes = stop-start
        i = np.repeat(ids, sizes)
        j = np.arange(len(i)) + (stop-sizes.cumsum())[i]
        u, v = order[i], order[j]
        close = (x[u]-x[v])**2 + (y[u]-y[v])**2 < D**2
        u, v = u[close], v[close]
        assert np.all(mark[u] != mark[v])
        survives[np.where(mark[u] > mark[v], u, v)] = False
    return survives


def geometry(rng):
    # Use one window covering every receiver disk in all three panels.
    # An additional guard of width D accounts for Matérn thinning.
    x, y, marks = parents(rng, R+MAX_TAU+D)
    present = thin(x, y, marks) & (x*x+y*y <= (R+MAX_TAU)**2)
    assert present[0]
    return x[present], y[present]


def decode(x, y, r, noise):
    """Put the receiver at (-r,0) relative to the tag. Equations (9),(18).

    The same exterior power remains at every stage up to the tag.
    The two rows use zero exterior power and the full upper bound (6).
    """
    sq = (x+r)**2+y*y
    prefix = np.flatnonzero(sq <= r*r)
    order = prefix[np.lexsort((y[prefix], x[prefix], sq[prefix]))]
    k = int(np.flatnonzero(order == 0)[0])+1
    order = order[:k]
    power = np.maximum(1., sq/P['r0']**2)**(-P['beta']/2)
    signal = power[order]
    power[order] = 0.
    outside_prefix = power[sq <= R**2].sum()
    interference = outside_prefix + np.r_[np.cumsum(signal[:0:-1])[::-1], 0.]
    ratios = signal/(noise + interference + np.array([[0.], [TAIL]]))
    delays = np.where(ratios >= P['eta0'], P['m']/np.log2(1+ratios), np.inf)
    d, d_upper = delays.max(axis=1)
    return d, d_upper, k, delays[0,-1], float(ratios[1].min())


def write_panel(db, values):
    p, radii = PANELS[db], RADII[db]
    suffix = '' if db == -50 else f'_{-db}dB'
    delay, upper, rank, virtual, min_ratio = values.transpose(2, 0, 1)
    bounds = np.array([p['m']/math.log2(1+eta(r, p)) for r in radii])
    assert np.all(np.isfinite(values)) and min_ratio.min() >= P['eta0']
    assert np.all(virtual <= delay) and np.all(delay <= upper)
    assert np.all(upper <= bounds[None, :]*(1+1e-12)) and bounds.max() <= T
    assert np.all(delay[rank == 1] == virtual[rank == 1])
    out = ROOT/'simulations'/'cellular_delay'
    out.mkdir(exist_ok=True, parents=True)
    table = np.column_stack((radii, delay.mean(0), delay.min(0), delay.max(0),
                             bounds, upper.mean(0), (upper-delay).max(0),
                             rank.mean(0), (delay > virtual).mean(0)))
    names = ('r,mean_delay,min_delay,max_delay,bound_delay,mean_upper,'
             'max_tail_effect,mean_rank,earlier_stage_fraction')
    np.savetxt(ROOT/'figures'/f'delay_data{suffix}.csv', table, delimiter=',',
               fmt='%.12g', header=names, comments='')
    # Store every unfiltered realization, including the target-only delay.
    with (out/f'trials{suffix}.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['trial', 'r', 'D', 'D_upper', 'rank', 'd_target', 'min_srinr_lower'])
        for j, trial in enumerate(values):
            for r, (d, u, k, v, s) in zip(radii, trial):
                writer.writerow((j+1, f'{r:.12g}', f'{d:.10f}', f'{u:.10f}',
                                 int(k), f'{v:.10f}', f'{s:.12g}'))
    report = dict(parameters=p, seed=SEED, trials=TRIALS, distances=len(radii),
                  parent_intensity=LAMBDA, minimum_separation=D, window=R,
                  guard=D, tau0=TAU[db], deadline=T, edge_bound=float(bounds[-1]),
                  tail_power_bound=TAIL, max_delay_error=float((upper-delay).max()),
                  worst_srinr_lower=float(min_ratio.min()),
                  number_of_failures=int((~np.isfinite(delay)).sum()),
                  edge_mean=float(delay[:,-1].mean()),
                  edge_mean_upper=float(upper[:,-1].mean()),
                  edge_rank_mean=float(rank[:,-1].mean()),
                  edge_earlier_stage_count=int((delay[:,-1]>virtual[:,-1]).sum()))
    (out/f'summary{suffix}.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


def main():
    rng = np.random.default_rng(SEED)
    values = {db: np.empty((TRIALS, len(r), 5)) for db, r in RADII.items()}
    for j in range(TRIALS):
        x, y = geometry(rng)
        for db, p in PANELS.items():
            values[db][j] = [decode(x, y, r, p['gamma0']) for r in RADII[db]]
    for db in PANELS:
        write_panel(db, values[db])


if __name__ == '__main__':
    main()
