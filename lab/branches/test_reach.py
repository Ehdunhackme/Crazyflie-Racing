"""Direct LP, independent coordinates, degenerate ranks and finite bounds."""
import numpy as np
from .reach import residual,pressure,reserve_error

def test(n=120):
    from scipy.optimize import linprog
    import warnings
    from scipy.optimize import OptimizeWarning
    rng=np.random.default_rng(17305)
    h=17
    g=rng.normal(size=(n,2,h))*.19
    g[::3,0,:]=g[::3,1,:]*.67
    g[::5,:,6:]=0.
    g[::7,1]=0.
    g[0]=0.
    x=rng.normal(size=(n,2))*2.5
    values=residual(g,x)
    assert (values>=residual(g,x,coupled=False)).all()
    brute=[]
    for a,b in zip(g,x):
        A=np.vstack((a,-a))
        A=np.column_stack((A,-np.ones(len(A))))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',OptimizeWarning)
            r=linprog(np.r_[np.zeros(h),1.],A_ub=A,b_ub=np.r_[b,-b],
                      bounds=[(-.88,.88)]*h+[(0,None)],method='highs',options={'threads':1})
        assert r.success
        brute.append(r.fun)
    diff=np.max(np.abs(values-brute))
    assert diff<2.e-7,diff
    # Both are reachable in isolation. Sharing the control makes it impossible.
    a=np.array([[[1.],[2.]]])
    b=np.array([[.6,-1.2]])
    assert residual(a,b,coupled=False)[0]==0.
    assert np.isclose(residual(a,b)[0],.8)
    u=rng.normal(size=(n,h,3))
    e=rng.normal(size=(n,2,2))
    response=rng.normal(size=(n,2,h,2))
    q=reserve_error(response,e,u,True)
    for i in range(n):
        want=[]
        for k in (0,1):
            mat=response[i,:,:,k]
            goal=e[i,:,k]+mat@u[i,:,k+1]
            want.append(residual(mat[None],goal[None])[0])
        assert np.isclose(q[i],max(want))
    assert not pressure(response,e,np.zeros((n,2)),u,True).any()
    print('Two-plane minimax',n,'LPs max absolute error',diff,'m. Shared control example',residual(a,b)[0])
if __name__=='__main__':test()
