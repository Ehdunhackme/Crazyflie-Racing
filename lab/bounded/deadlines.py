"""Extra registered test at one second per gate, on all five fits together.

The event is all five frozen fits making the deadline on a course. An exact
conditional test uses the direction of the non-tied courses, only for the
primary setting, corrected across all nominated comparisons. It cannot
establish anything about retraining the method on other seeds.
"""
from math import comb,log10
from fractions import Fraction
import numpy as np
from .metrics import interval,integer_mean

LIMIT=8.
TIMES=(7.,7.5,LIMIT,8.5)
def tail(i,j):
    n=int(i+j)
    k=int(min(i,j))
    if n==0:return Fraction(1)
    # For p=1/2 the two equal tails have denominator 2**n.
    return min(Fraction(1),Fraction(sum(comb(n,h) for h in range(k+1)),1<<(n-1)))

def holm(chances):
    ordered=sorted(chances,key=lambda key:chances[key])
    prev=Fraction(0)
    p={}
    for i,key in enumerate(ordered):
        prev=min(Fraction(1),max(prev,(len(ordered)-i)*chances[key]))
        p[key]=prev
    return p

def strict(a,b):
    x=a.all(0)
    y=b.all(0)
    w,l=int((x&~y).sum()),int((~x&y).sum())
    return dict(n=int(x.size),left=int(x.sum()),right=int(y.sum()),wins=w,losses=l),tail(w,l)

def text(p):
    # String representation avoids floating point underflow in JSON.
    if p>=Fraction(1,10**280):return f'{float(p):.10g}'
    power=log10(p.numerator)-log10(p.denominator)
    return f'{10**(power-(power//1)):.9f}e{int(power//1)}'

def data(table,main,boot):
    strict_pairs={}
    chances={}
    counts={}
    for name,rec in table.items():
        counts[name]=[int((rec.ok&(rec.time<=t)).sum()) for t in TIMES]
    a=table[main]
    x=a.ok&(a.time<=LIMIT)
    for rival,b in table.items():
        if rival==main:continue
        y=b.ok&(b.time<=LIMIT)
        strict_pairs[rival],chances[rival]=strict(x,y)
        z=x.astype(int)-y.astype(int)
        strict_pairs[rival].update(allStartsPctDelta=100*integer_mean(z),
            allStartsPctCI=interval(100*boot.mean(z)))
    adj=holm(chances)
    for name,p in adj.items():
        strict_pairs[name].update(p=text(chances[name]),holm=text(p))
    return dict(method=main,at=LIMIT,starts=int(x.size),times=list(TIMES),
                finishedBy=counts,allFits=strict_pairs)

def test():
    assert tail(0,0)==tail(1,2)==tail(99,99)==1
    assert tail(2,8)==Fraction(112,1024)
    assert tail(0,11)==Fraction(1,1024)
    assert text(tail(0,2048)).endswith('e-617')
    ch={c:Fraction(i,100) for c,i in zip('dacbe',[49,1,3,3,99])}
    assert holm(ch)=={c:Fraction(i,100) for c,i in zip('abcde',[5,12,12,98,99])}
    a=np.array([[True,False,True],[True,True,True]])
    b=np.array([[False,True,False],[True,False,True]])
    r,p=strict(a,b)
    assert (r['wins'],r['left'],r['losses'],r['right'],p)==(2,2,0,0,Fraction(1,2))
    print('Paired deadlines, exact conditional tails, Holm adjustment OK.')
if __name__=='__main__':test()
