"""Verify the finite fast-fading experiment by direct complex-domain replay."""
import math
import json
import numpy as np
from simulate_cf_fast import ROOT, OUT, TRIALS, NAMES, CHUNK, FADING_SEED
from simulate_cf_delay import (SEED, BATCH, TAU, BITS, BETA, R0, ETA0, N, RX,
                               samples, simulate)


def direct(index,coords,stop):
    """Use explicit complex channels, sorted distances and independent prefix sums."""
    distances = np.linalg.norm(RX[:,:,None,:]-coords.reshape(1,1,-1,2),axis=-1)
    order = np.argsort(distances,axis=-1)
    assert np.all((distances<TAU).sum(axis=-1)==3)
    loss = np.maximum(1.,distances/R0)**(-BETA)
    rng = np.random.default_rng([FADING_SEED,index])
    rng_ph = np.random.default_rng([34567,index])
    blocks = []
    for _ in range(math.ceil(stop/CHUNK)):
        draws = rng.exponential(size=(2,N,3*N,CHUNK))
        delta = rng.uniform(0.,2*np.pi,size=(N,3*N-3,CHUNK))
        second = rng.exponential(size=draws.shape)
        # Reconstruct a pair of complex links having the sampled phase
        # difference after rotation by their respective desired channels.
        angles = rng_ph.uniform(0.,2*np.pi,size=draws.shape)
        angles[1,:,3:] = angles[0,:,3:] - angles[0,:,1:2] + angles[1,:,1:2] + delta
        blocks.append(np.sqrt(np.stack([draws,(draws+second)/2]))*np.exp(1j*angles))
    gains = np.concatenate(blocks,axis=-1)
    stages = []
    def hit(ratio):
        cumulative = np.cumsum(np.where(ratio>=ETA0,np.log1p(ratio)/np.log(2.),0.),axis=-1)
        return 1+np.sum(cumulative<BITS,axis=-1)

    for i in range(N):
        channels = np.empty((2,2,3*N,gains.shape[-1]),dtype=complex)
        for j in range(2):
            ids = np.r_[order[i,j,:3], np.sort(order[i,j,3:])]
            channels[:,j] = gains[:,j,i][:,np.argsort(ids)] * np.sqrt(loss[i,j,:,None])
        delays = np.full((2,2,3), np.inf)
        first = []
        for j in range(2):
            p = abs(channels[:,j])**2
            prefix = np.zeros(2,dtype=int)
            for k,tx in enumerate(order[i,j,:3]):
                ix = order[i,j,k+1:]
                t = hit(p[:,tx]/p[:,ix].sum(axis=1))
                if k==0:
                    first.append(t)
                prefix = np.maximum(prefix,t)
                delays[:,j,tx%3] = prefix
        siso = delays.min(axis=1).max(axis=1)
        for j in range(2):
            channels[:,j,order[i,j,0]]=0
        target = channels[:,:,3*i+1].copy()
        channels[:,:,3*i+1] = 0
        projection = np.einsum('sbt,sbwt->swt',target.conj(),channels)
        ratio = np.sum(abs(target)**2,axis=1)**2/np.sum(abs(projection)**2,axis=1)
        mrc = np.maximum(hit(ratio),np.maximum(*first))
        stages.append(np.stack([siso,mrc],axis=-1))
    return np.max(stages,axis=0).reshape(-1).astype(int)


def main():
    data = np.loadtxt(OUT/'network_delays.csv',dtype=int,delimiter=',',skiprows=1)
    base_path = ROOT/'simulations'/'cf_delay'/'network_delays.csv'
    base = np.loadtxt(base_path,dtype=int,delimiter=',',skiprows=1,max_rows=TRIALS)
    assert data.shape == (TRIALS,len(NAMES))
    geometry, phases = [np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(2)]
    for start in range(0,TRIALS,BATCH):
        n = min(BATCH,TRIALS-start)
        coords,theta = samples(n,geometry,phases)
        np.testing.assert_array_equal(simulate(coords,theta),base[start:start+n])
        for i in range(start,start+n):
            if i in (0,1,2,127,128,TRIALS-1):
                np.testing.assert_array_equal(direct(i,coords[i-start],data[i].max()),data[i])
                print('Complex replay matches layout', i)
    print('All',TRIALS,'baseline layout results match.')
    report = json.loads((OUT/'report.json').read_text())
    cdf = np.genfromtxt(ROOT/'figures'/'cf_fast.csv',delimiter=',',names=True)
    for k,key in enumerate(NAMES):
        x = data[:,k]
        y = [(x<=t).mean() for t in cdf['T']]
        np.testing.assert_array_equal(y,cdf[key])
        for p,q in zip(report['quantile_levels'],report['network_span_channel_uses'][key]['quantiles']):
            assert (x<q).mean()<p<=(x<=q).mean()
    print('All empirical CDFs and percentiles match.')


if __name__ == '__main__':
    main()
