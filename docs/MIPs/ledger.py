#!/usr/bin/env python3
"""Integer dividend accounting reference, not consensus serialization or authorization."""
from dataclasses import dataclass
import random
Q=1<<64
@dataclass
class Bond:
    value:int
    checkpoint:int
    accrued:int=0 # scaled units
    active:bool=True

class Ledger:
    def __init__(self):
        self.A=0; self.B=0; self.reserve=0; self.dust=0; self.bonds={}
        self.credited=0;self.paid=0;self.burned=0
    def activate(self,k,v):
        assert k not in self.bonds and v>0
        self.bonds[k]=Bond(v,self.A);self.B+=v;self.check()
    def settle(self,k):
        b=self.bonds[k]
        if b.active:b.accrued+=b.value*(self.A-b.checkpoint);b.checkpoint=self.A
    def retire_dust(self):
        whole,self.dust=divmod(self.dust,Q)
        self.reserve-=whole; self.burned+=whole
    def credit(self,d):
        assert d>=0
        if not self.B:return 0 # never minted
        step,rem=divmod(d*Q,self.B)
        self.A+=step;self.reserve+=d;self.credited+=d;self.dust+=rem
        self.retire_dust();self.check();return d
    def expire(self,k):
        b=self.bonds[k];assert b.active
        self.settle(k);self.B-=b.value;b.active=False
        whole,frac=divmod(b.accrued,Q);b.accrued=whole*Q;self.dust+=frac
        self.retire_dust()
        if not b.accrued:del self.bonds[k]
        self.check()
    def claim(self,k,limit=(1<<64)-1):
        self.settle(k);b=self.bonds[k];v=min(b.accrued//Q,limit)
        b.accrued-=v*Q;self.reserve-=v;self.paid+=v
        if not b.active and not b.accrued:del self.bonds[k]
        self.check();return v
    def check(self):
        assert self.B==sum(b.value for b in self.bonds.values() if b.active)
        owed=sum(b.accrued+(b.value*(self.A-b.checkpoint) if b.active else 0) for b in self.bonds.values())
        assert self.reserve*Q==owed+self.dust
        assert self.reserve==self.credited-self.paid-self.burned
        assert self.reserve>=0 and 0<=self.dust<Q

if __name__=='__main__':
    rng=random.Random(932);l=Ledger();serial=0
    for i in range(15000):
        active=[k for k,b in l.bonds.items() if b.active]
        r=rng.randrange(4)
        if r==0 or not l.bonds:
            l.activate(serial,1<<rng.randrange(37,50));serial+=1
        elif r==1:l.credit(rng.randrange(1<<28))
        elif r==2 and active:l.expire(rng.choice(active))
        else:l.claim(rng.choice(list(l.bonds)),rng.randrange(1,1<<29))
    for k in list(l.bonds):
        if l.bonds[k].active:l.expire(k)
        if k in l.bonds:l.claim(k)
    assert l.reserve==l.dust==0 and not l.bonds
    print('15,000 randomized ledger operations: conservation invariant passed; final reserve zero')
