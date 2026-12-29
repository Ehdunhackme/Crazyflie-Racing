"""Compare the aggregated sensitivity code to deleting rows and sorting again."""
from collections import Counter
from fractions import Fraction
from random import Random
from .influence import study

def brute(bench,n,s,keep):
    results={}
    for k,r in bench.items():
        q=[a for j,a in enumerate(r) if keep(j//n,j%n)]
        t=[round(a[2]*200) for a in q if a[1]==1]
        results[k]=(-sum(a[0] for a in q),-len(t),Fraction(sum(t),len(t)) if t else 0)
    return sorted(k for k,v in results.items() if v==min(results.values()))

def test(table,n,s):
    ids=[1003+i*7 for i in range(n)]
    z=study(table,sorted(table),range(s),ids,'a')
    base=brute(table,n,s,lambda i,j:True)
    assert base==z['leaders']
    assert z['fitOnly']==[brute(table,n,s,lambda i,j:i==k) for k in range(s)]
    assert z['omitFit']==[brute(table,n,s,lambda i,j:i!=k) for k in range(s)]
    changed=[];groups=Counter()
    for k in range(n):
        winners=brute(table,n,s,lambda i,j:j!=k)
        groups[tuple(winners)]+=1
        if winners!=base:changed.append(ids[k])
    assert changed==z['changed']
    assert groups=={tuple(r['leaders']):r['n'] for r in z['removals']}
    assert sum(r for names,r in groups.items() if 'a' in names)==z['layoutLeads']
    assert sum(r for names,r in groups.items() if 'a' in names and len(names)>1)==z['layoutTies']
    return z

def main():
    fast=(8,1,6.995);slow=(8,1,7.);miss=(7,3,5.)
    z=test({'a':[fast]*6,'b':[slow]*6,'c':[fast,miss]*3},3,2)
    assert z['leaders']==['a'] and z['gates']==z['finishes']==['a','b']
    z=test({'a':[miss]+[fast]*5,'b':[slow]*6},3,2)
    assert z['changed']==[1003] and z['fitLeads']==1 and z['layoutLeads']==1
    z=test({'a':[miss]*6,'b':[miss]*6},3,2)
    assert z['leaders']==['a','b'] and z['layoutTies']==3
    rng=Random(421)
    for i in range(100):
        n,s=rng.randint(2,15),rng.randint(2,6)
        pick=[fast,slow,miss,(5,2,3.),(4,4,20.),(8,1,7.14)]
        test({k:rng.choices(pick,k=n*s) for k in 'abcdef'},n,s)
    print('103 fields verified against direct removal, including ties and no finish.')

if __name__=='__main__':main()
