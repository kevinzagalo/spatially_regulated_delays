"""Finite cell-free SIC under unit-mean fast Rayleigh and Nakagami fading.

Run python3 scripts/simulate_cf_fast.py --jobs 3. Requires only NumPy.
Layouts match the first 2,000 deployments of simulate_cf_delay.py.
For each layout, use common power and phase draws for SISO and MRC.
"""
from pathlib import Path
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from simulate_cf_delay import (SEED, BATCH, SIDE, PITCH, JITTER, TAU, BITS,
    BETA, R0, ETA0, N, RX, STAGES, TARGETS, samples)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'simulations' / 'cf_fast'
TRIALS, CHUNK, FADING_SEED = 2000, 40, 2026121805
NAMES = ('siso_k1', 'mrc_k1', 'siso_k2', 'mrc_k2')


def layouts(n):
    geometry, phases = [np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(2)]
    for start in range(0,n,BATCH):
        coords,_ = samples(min(BATCH,n-start), geometry, phases)
        yield from enumerate(coords,start)


def geometry(coords):
    dist = np.linalg.norm(RX.transpose(1,0,2)[:,:,None,:]-coords.reshape(1,1,-1,2),axis=-1)
    local_order = np.stack([STAGES.T,np.tile(TARGETS,(2,1)),STAGES.T[::-1]],axis=-1)
    # Remaining 72 columns keep the same transmitter order at each receiver.
    far = np.where(dist[0] >= TAU)[1].reshape(N,-1)
    assert np.array_equal(far,np.where(dist[1]>=TAU)[1].reshape(N,-1))
    ids = np.concatenate([local_order,np.broadcast_to(far,(2,)+far.shape)],axis=2)
    d = np.take_along_axis(dist,ids,axis=2)
    assert (np.diff(d[:,:,:3],axis=2)>0).all() and (d[:,:,2]<TAU).all()
    return np.maximum(1.,d/R0)**(-BETA)


def ratios(p,cosine):
    # p[branch,group,transmitter,use]. The first three entries are
    # the local transmitter, central message and opposite transmitter.
    near,central,opposite = p[:,:,0],p[:,:,1],p[:,:,2]
    remote = p[:,:,3:]
    outside = remote.sum(axis=2)
    local = np.stack([near/(central+opposite+outside),central/(opposite+outside),
                      opposite/outside],axis=1).reshape(6,N,CHUNK)
    # Each remote transmitter contributes a common symbol. The relative
    # phase of its two MRC terms is uniform even conditional on the target
    # phases, independently for each such interferer. The two opposite
    # transmitters differ across the branches, hence give no cross term.
    cross = (np.sqrt(remote[0]*remote[1])*cosine).sum(axis=1)
    quadratic = (central*(opposite+outside)).sum(axis=0)
    quadratic += 2*np.sqrt(central[0]*central[1])*cross
    assert (quadratic>0).all()
    combined = central.sum(axis=0)**2/quadratic
    return np.concatenate([local,combined[None]],axis=0)


def network(times):
    prefix = np.maximum.accumulate(times[:6].reshape(2,3,N),axis=1)
    siso = np.minimum(prefix[0],prefix[1,::-1]).max()
    mrc = max(prefix[:,0].max(),times[6].max())
    return int(siso),int(mrc)


def trajectory(item):
    index,coords = item
    loss = geometry(coords)
    rng = np.random.default_rng([FADING_SEED,index])
    totals = np.zeros((2,7,N))
    times = np.zeros_like(totals,dtype=np.int64)
    offset = 0
    while not times.all():
        dims = (*loss.shape,CHUNK)
        # One exponential for Rayleigh. The average of two independent
        # unit exponentials has shape 2 and rate 2. Common random numbers
        # pair the two laws while preserving each marginal iid process.
        p = rng.exponential(size=dims)
        p *= loss[...,None]
        cosine = np.cos((2*np.pi)*rng.random((N,3*N-3,CHUNK)))
        for k in (0,1):
            if k:
                p += rng.exponential(size=dims)*loss[...,None]
                p *= .5
            z = ratios(p,cosine)
            z[z<ETA0] = 0
            service = np.cumsum(np.log2(1+z),axis=-1) + totals[k,:,:,None]
            passed = service>=BITS
            crossed = (times[k]==0)&passed[:,:,-1]
            times[k][crossed] = offset + 1 + np.argmax(passed[crossed],axis=-1)
            totals[k] = service[:,:,-1]
        offset += CHUNK
    return network(times[0])+network(times[1])


def export(data):
    OUT.mkdir(exist_ok=True,parents=True)
    (ROOT/'figures').mkdir(exist_ok=True)
    assert data.shape == (TRIALS,4) and np.all(data>0)
    np.savetxt(OUT/'network_delays.csv',data,delimiter=',',fmt='%d',
               header=','.join(NAMES),comments='')
    grid = np.arange(data.min()-1,data.max()+2)
    cdf = np.array([np.searchsorted(np.sort(a),grid,side='right')/TRIALS
                    for a in data.T]).T
    with (ROOT/'figures'/'cf_fast.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('T',*NAMES))
        writer.writerows((int(t), *row) for t,row in zip(grid,cdf))
    quantiles = [.05,.5,.95,.99]
    stats = {key:dict(minimum=int(x.min()),maximum=int(x.max()),
                      mean=float(x.mean()),quantiles=np.quantile(x,quantiles,
                      method='inverted_cdf').tolist()) for key,x in zip(NAMES,data.T)}
    summary = dict(geometry_seed=SEED, fading_seed=FADING_SEED,
        deployments=TRIALS,numpy_version=np.__version__,chunk=CHUNK,
        groups=[SIDE,SIDE],pitch_m=PITCH,central_displacement_m=JITTER,
        tau_m=TAU,r0_m=R0,beta=BETA,bits=BITS,eta0_linear=ETA0,
        noise=0, fading_power='Gamma(kappa, rate=kappa), iid across links and uses',
        phase='iid uniform [0,2pi), sampled through relative phases',
        coupling='paired across methods, shared exponential and relative phases across fading laws',
        boundary='finite planar array, no wraparound or external transmitters',
        receivers=2*N,transmitters=3*N,quantile_levels=quantiles,
        network_span_channel_uses=stats,
        mrc_strictly_faster_fraction=[float((data[:,i+1]<data[:,i]).mean()) for i in (0,2)])
    (OUT/'report.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = []
        for i,row in enumerate(pool.map(trajectory,layouts(TRIALS),chunksize=4),1):
            rows.append(row)
            if i%200 == 0:
                print(i,'paired deployments',flush=True)
    export(np.array(rows))
