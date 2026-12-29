"""Use the course, including all fixed seeds, as a unit for rare failures."""
import math
from functools import lru_cache
import numpy as np

@lru_cache(None)
def upper(k,n,alpha=.05):
    """One-sided exact binomial limit, via a log-sum for rare events.

    Conditional on the fixed policy seeds and an iid layout generator,
    P(number of failed layouts <= k | p_upper) = alpha.
    """
    assert 0<=k<=n and n>0 and 0<alpha<1
    if k==n:return 1.
    if k==0:return -math.expm1(math.log(alpha)/n)
    j=np.arange(k+1,dtype=float)
    coeff=np.array([math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1) for i in range(k+1)])
    lo,hi=0.,1.
    for _ in range(54):
        p=(lo+hi)*.5
        if p>=1.:break
        cdf=np.exp(coeff+j*math.log(p)+(n-j)*math.log1p(-p)).sum()
        if cdf>=alpha:lo=p
        else:hi=p
    return .5*(lo+hi)

def by_course(completed):
    """A failure means any of the tested policy fits failed this course."""
    ok=np.asarray(completed,dtype=bool)
    assert ok.ndim==2
    failures=(~ok).sum(axis=0)
    count=int((failures>0).sum())
    n=len(failures)
    return dict(n=n,policies=len(ok),anyFailure=count,
                failureCounts=np.bincount(failures,minlength=len(ok)+1).tolist(),
                upper95=upper(count,n))

def test():
    assert abs(upper(0,512)-(1-.05**(1/512)))<1.e-14
    assert abs(upper(3,4)-.95**.25)<1.e-14
    x=by_course(np.array([[True,False,True],[True,False,False]]))
    assert x['anyFailure']==2 and x['failureCounts']==[1,1,1]
    for n in [23,512,1536]:
        last=0.
        for k in [0,1,2,3,n//2,n-1,n]:
            p=upper(k,n)
            assert last<p<=1.
            last=p
            if k<n:
                # Independent small-tail calculation or complement check.
                if k==n-1:assert abs(p**n-.95)<2e-10
                if k<5:
                    cdf=sum(math.comb(n,j)*p**j*(1-p)**(n-j) for j in range(k+1))
                    assert abs(cdf-.05)<1.e-10
    print('Course-level exact confidence limits OK')

if __name__=='__main__':test()
