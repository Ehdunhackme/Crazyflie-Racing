"""Forecast-only comparator. Bank of linear Gaussian sinusoid regressions.

Each hypothesis has a fixed frequency. Regress the equilibrium, phase and
apparent scale using information-form updates. Only successful fits before
the cut are used. This never sees the test speed, true phase or gate size.
"""
import numpy as np

def predict(inputs,rows,ids):
    out=np.empty((21,len(rows),3))
    for n,(i,k) in enumerate(zip(rows,ids)):
        # [time, fitted relative center xyz, drone position xyz]
        z=np.array([[.1*j,*x[i,17+6*k:20+6*k],*x[i,:3]]
                    for j,x in enumerate(inputs) if x[i,22+6*k]>.5])
        out[:,n]=bank(z,.1*(len(inputs)-1)+np.arange(21)*.1)
    return out

def bank(z,queries):
    w=np.linspace(.7,6.7,49)
    time=z[:,0];rel=z[:,1:4];abspos=rel+z[:,4:7]
    def design(t):
        a=w[:,None]*t[None]
        B=np.zeros((len(w),len(t),3,6))
        B[:,:,:,:3]=np.eye(3)
        B[:,:,1,3]=np.sin(a);B[:,:,1,4]=np.cos(a)
        B[:,:,2,3]=.62*np.cos(a);B[:,:,2,4]=-.62*np.sin(a)
        return B
    # Unknown apparent scale because the circle fit assumes a 0.75 m rim.
    # The same bias affects the three measured components of relative position.
    H=design(time)
    H[:,:,:,5]=rel
    loc=np.array([abspos[0,0],0.,2.1,0.,0.,0.])
    precision=1./np.array([4.,.85,.55,.3,.3,.045])**2
    noise=np.array([.035,.04,.04])+np.maximum(rel[:,:1],0)*np.array([.016,.007,.007])
    A=(H/noise[None,:,:,None]).reshape(len(w),-1,6)
    b=(abspos/noise).reshape(-1)
    # Matrix determinant lemma and Woodbury identity for the evidence.
    info=A.transpose(0,2,1)@A+np.diag(precision)
    rhs=A.transpose(0,2,1)@b+precision*loc
    posterior=np.linalg.solve(info,rhs[:,:,None]).squeeze(-1)
    score=.5*((posterior*rhs).sum(1)-np.linalg.slogdet(info)[1])
    weight=np.exp(score-score.max());weight/=weight.sum()
    return np.einsum('wtij,wj,w->ti',design(queries),posterior,weight)
