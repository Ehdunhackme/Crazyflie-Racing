"""Project nominal progress into the available control intervals.

For each lane with W positive diagonal, solve

  min .5 ||d-ref||^2 + .5 (error - A d)' inv(D) (error - A d)
  s.t. lower <= d <= upper, D = damping * inv(W).

There are 3H primal variables and four dual variables. The dual gradient is
D z + A clip(ref + A' z) - error. Its generalized Hessian has a contribution
only from columns of A whose commands are free. No simulator labels are used.
"""
import numpy as np

def primal(z, a, ref, lo, hi):
    v=ref+np.einsum('nij,ni->nj',a,z)
    return np.clip(v,lo,hi),v

def gram(a,diag,free=None):
    b=a if free is None else a*free[:,None,:]
    h=b@a.transpose(0,2,1)
    k=np.arange(a.shape[1])
    h[:,k,k]+=diag
    return h

def gradient(z,a,e,diag,d):
    return diag*z + np.einsum('nij,nj->ni',a,d) - e

def objective(z,e,diag,d,v):
    return ((.5*diag*z-e)*z).sum(-1)+((v-.5*d)*d).sum(-1)

def solve(a,e,diag,ref,lo,hi,*,tol=5e-9,max_steps=36,trace=None):
    """Batched semismooth Newton solve with a convex dual line search.

    Return the feasible controls, not the unconstrained search direction.
    Recompute the active set after each accepted step, including releases.
    """
    n=len(a)
    z=np.linalg.solve(gram(a,diag),(e-np.einsum('nij,nj->ni',a,ref))[...,None])[...,0]
    d,v=primal(z,a,ref,lo,hi)
    ix=np.arange(n)
    for step in range(max_steps+1):
        g=gradient(z[ix],a[ix],e[ix],diag[ix],d[ix])
        residual=np.abs(g).max(1)
        pending=residual>tol
        if trace is not None:trace.append((len(ix),int(pending.sum()),float(residual.max())))
        if not pending.any():
            if not np.isfinite(d).all() or not np.isfinite(residual).all():
                raise FloatingPointError('nonfinite box solution')
            return d
        ix=ix[pending]
        if step>=max_steps:raise ArithmeticError(('box residual',float(residual.max()),len(ix)))
        g=g[pending]
        free=(v[ix]>lo[ix])&(v[ix]<hi[ix])
        h=gram(a[ix],diag[ix],free)
        direction=np.linalg.solve(h,g[...,None])[...,0]
        before=objective(z[ix],e[ix],diag[ix],d[ix],v[ix])
        descent=(g*direction).sum(1)
        # Convex continuous objective with piecewise quadratic regions.
        # A pure Newton step can cross several regions when a limit releases.
        rows=ix
        for j in range(25):
            t=.5**j
            candidate=z[rows]-t*direction
            dc,vc=primal(candidate,a[rows],ref[rows],lo[rows],hi[rows])
            now=objective(candidate,e[rows],diag[rows],dc,vc)
            accept=now<=before-1e-4*t*descent+1e-13*(1+np.abs(before))
            ii=rows[accept]
            z[ii],d[ii],v[ii]=candidate[accept],dc[accept],vc[accept]
            if accept.all():break
            retry=~accept
            rows,direction,before,descent=rows[retry],direction[retry],before[retry],descent[retry]
        else:raise ArithmeticError('no descent in box subproblem')
    raise AssertionError('unreachable')
