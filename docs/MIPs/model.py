#!/usr/bin/env python3
"""Reproducible MIP study. Python 3, NumPy, SciPy. All rewards normalized to scheduled S.
No live chain data or endogenous price, difficulty, attack or miner-entry model.
"""
import math
import numpy as np
from scipy.stats import binom
from functools import lru_cache
W=20160; C=263; UNIT=128; BLOCKS_DAY=1440

def shares(n,c,beta=1.,alpha=.5):
    t=1-beta*(1-np.minimum(1,c/np.maximum(n,1)))
    d=(1-t)*np.minimum(t,alpha)
    return np.array([t,d,1-t-d])

@lru_cache(None)
def expected(p,c=C,w=W,beta=1.):
    if p==0: return np.array([1.,0.,0.]) # no discovered blocks, not used in weighted sum
    # Exactly W-1 prior block slots, conditional on current win (iid hash shares).
    k=np.arange(w)
    prob=binom.pmf(k,w-1,p)
    return shares(k+1,c,beta)@prob

def equal(b,c=C,w=W,beta=1.):
    if b==0:return np.array([1-beta,0.,beta])
    return expected(1/b,c,w,beta)

def groups(groups,c=C,w=W,beta=1.):
    """(hash fraction, standard bonds assigned), uniform random dispatch within group."""
    assert abs(sum(p for p,b in groups)-1)<1e-9
    rows=[p*(expected(p/b,c,w,beta) if b else np.array([1-beta,0.,beta])) for p,b in groups]
    return np.sum(rows,axis=0),rows

def sim(groups,c=C,w=W,blocks=201600,seed=20261129,policy='least'):
    """Adaptive per-bond selection, rolling exact block slots, W-block warmup."""
    rng=np.random.default_rng(seed); ps=[p for p,b in groups]; sizes=[b for p,b in groups]
    start=np.cumsum([0]+sizes); counters=np.zeros(start[-1],dtype=np.int64)
    ring=np.full(w-1,-1,dtype=np.int64); out=np.zeros((len(groups),3)); wins=np.zeros(len(groups),int)
    for h,g in enumerate(rng.choice(len(groups),size=blocks+w,p=ps)):
        a,b=start[g:g+2]; selected=-1
        if a!=b:
            selected=a+(int(np.argmin(counters[a:b])) if policy=='least' else int(rng.integers(b-a)))
            reward=shares(counters[selected]+1,c)
        else: reward=np.array([0.,0.,1.])
        if h>=w:out[g]+=reward;wins[g]+=1
        slot=h%(w-1); old=ring[slot]
        if old>=0:counters[old]-=1
        if selected>=0:counters[selected]+=1
        ring[slot]=selected
    return out/blocks,wins/blocks

def fixed_split(S,n,value,h,start=550000,end=679600):
    """Exact proposed consensus arithmetic. value=None means unbonded."""
    if h<start:return S,0,0
    elapsed=min(h-start,end-start); ramp=end-start
    if value is None:
        m=S*(ramp-elapsed)//ramp; return m,0,S-m
    assert 1<=n<=W and value>=128*(1<<30)
    den=128*(1<<30)*n; num=min(den,263*value)
    a=den*(ramp-elapsed)+num*elapsed; b=den*ramp
    m=S*a//b; lost=S-m; d=min(lost*a//b,lost//2,S//4)
    return m,d,lost-d

def check():
    rng=np.random.default_rng(927); cases=0
    for _ in range(20000):
        S=int(rng.integers(0,1<<31))%((1<<30)+1); n=int(rng.integers(1,W+1)); v=1<<int(rng.integers(37,62)); h=int(rng.integers(540000,720000))
        m,d,u=fixed_split(S,n,v,h); assert m+d+u==S and min(m,d,u)>=0 and d<=S//4 and d<=(S-m)//2 and u>=d
        cases+=1
    print('integer invariant cases:',cases)

def fmt(a):return ' / '.join(f'{100*x:.4f}' for x in a)

def main():
    check()
    print('all percentages: miner / dividend / unminted')
    print('CAP SWEEP: standard bonds, equal mining, iid exact binomial')
    for c in (150,180,200,220,263,300):
        print(c,'minimum bonds',math.ceil(W/c),'nominal capital',math.ceil(W/c)*UNIT, '92 bonds',fmt(equal(92,c)))
    print('COLLATERAL PARTICIPATION, cap 263')
    for b in (1,10,25,30,46,50,60,70,77,80,92,97):print(b,fmt(equal(b)))
    print('WINDOW SWEEP, constant capacity/day (263/14), 92 evenly active')
    for days in (1,3,7,14,30):
        w=days*1440;c=C*days/14
        print(days,fmt(equal(92,c,w)), 'at exact mean quota',fmt(equal(92,w/92,w)))
    print('80% FARM / 20% COMMUNITY, community 20 mining bonds, 97 preexisting dividend bonds; farm bonds new')
    for farm in (0,1,10,30,46,60,62,77,92):
        totals,rows=groups([(0.8,farm),(0.2,20)])
        f= farm/(97+farm)
        farmgross=rows[0][0]+f*totals[1]
        print(farm,fmt(totals),f'farm gross {100*farmgross:.4f}%, community dividend {100*(1-f)*totals[1]:.4f}%')
    print('PHASE IN 46 mining bonds')
    for beta in (0,.25,.5,.75,1): print(beta,fmt(equal(46,beta=beta)))
    print('RENT: 80% farm, added standard bond, subsidy gains per day in S, uniform dispatch')
    prev=0.
    for b in range(1,81):
        val=BLOCKS_DAY*.8*expected(.8/b)[0]
        if b in (1,10,30,46,55,60,61,62,65,70,77,80):print(b,f'{val:.4f}',f'{val-prev:.4f}')
        prev=val
    print('SKEW, 92 mining bonds, 80/20 hash, farm 30 community 62')
    gs=[(.8,30),(.2,62)];print('iid',fmt(groups(gs)[0]))
    for seed in (17,42,91):
        res,win=sim(gs,seed=seed); print('least used',seed,fmt(res.sum(axis=0)), 'observed hash',win)
    print('ACTIVATION manipulation: fixed cap, other group 20 bonds, 20% hash')
    print('community own miner income per scheduled S independent of farm count:',.2*expected(.2/20)[0])
    print('CAPACITY at changing block rate: fixed 20160 heights; pure time comparison, 92 equal bonds')
    for speed in (.5,1,2,4):print(speed,fmt(equal(92)),fmt(expected(1/92,C,int(W*speed))))
    print('CONCENTRATION: two equally sized initial cohorts; reinvestment vs spend')
    for d in (.01,.10,.25):
        a=b=50.; initial=100.; daily_emission=.001*initial
        for day in range(1,1826):
            a+=daily_emission*d*a/(a+b)
            if day in (365,1825): print(d,day,100*a/(a+b))

if __name__=='__main__':main()
