"""Robust fractional coverage with a separation oracle for repeat-or-redraw batches."""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize_scalar
try: from highspy import Highs
except ImportError: from scipy.optimize._highspy._core import _Highs as Highs
from design import workload, group, plans, phi
from time import perf_counter

def worst(y,P,b,r):
    perm=np.argsort(-y,kind='stable')
    d=-np.diff(np.r_[y[perm],0.])
    ca,cb=P[:,perm].cumsum(axis=1)
    def val(t): return d@phi(t*ca+(1-t)*cb,b,r)
    ts=[0.,1.]
    if b>1 and r<1:ts.append(minimize_scalar(val,bounds=(0,1),method='bounded',options={'xatol':1e-10}).x)
    t=min(ts,key=val)
    return val(t),t

def cut(y,p,b,r):
    perm=np.argsort(-y,kind='stable')
    a=np.zeros_like(p);a[perm]=np.diff(np.r_[0.,phi(p[perm].cumsum(),b,r)])
    return a

def scenario(name,lib,seed):
    c,Q,_=workload(name,lib)
    w,A,groups=group(c,Q)
    rng=np.random.default_rng(2000+seed)
    P=np.array([rng.permutation(np.arange(1,129,dtype=float))**-1.1 for _ in range(3)])
    P/=P.sum(axis=1,keepdims=True)
    return c,Q,w,A,groups,P
def reduced(w,A,P,B,b,r,limit=400,tol=5e-5):
    # Eliminate gene variables using the support function of the storage cost.
    n,m=A.shape
    i,j=np.nonzero(A)
    h=Highs();h.setOptionValue('output_flag',False);h.setOptionValue('threads',1)
    h.setOptionValue('primal_feasibility_tolerance',1.e-8)
    h.setOptionValue('dual_feasibility_tolerance',1.e-8)
    h.addCols(n+1,np.r_[np.zeros(n),-1.],np.zeros(n+1),np.ones(n+1),0,[],[],[])
    def costrow(order):
        rank=np.empty(n,dtype=int);rank[order]=np.arange(n)
        first=np.full(m,n,dtype=int)
        np.minimum.at(first,j,rank[i])
        return np.bincount(order[first],weights=w/B,minlength=n)
    def add(y,ts):
        c=costrow(np.argsort(-y,kind='stable'))
        for t in ts:
            g=cut(y,t*P[0]+(1-t)*P[1],b,r)
            h.addRow(-np.inf,0.,n+1,np.arange(n+1),np.r_[-g,1.])
        h.addRow(-np.inf,1.,n,np.arange(n),c)
        return c
    u=np.ones(n)*min(1.,B/w.sum())
    best=worst(u,P,b,r)[0];sol=u
    add(P.mean(0)/(A@w),[0,.5,1])
    for it in range(limit):
        h.run();assert 'Optimal' in str(h.getModelStatus())
        ub=-h.getObjectiveValue()
        y=np.clip(np.array(h.getSolution().col_value[:n]),0,1)
        v,t=worst(y,P,b,r)
        c=add(y,[t])
        scale=max(1.,c@y);v/=scale
        if v>best:best=v;sol=y/scale
        if ub-best<tol:break
    return sol,best,ub,it+1
