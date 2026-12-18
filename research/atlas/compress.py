"""Sparsify a nested layout without losing homogeneous net savings."""
from physical import *
from scipy.optimize import linprog
def sparsify(y,A,w,P,B,b,r):
    i,j=np.nonzero(A);x=np.zeros(len(w));np.maximum.at(x,j,y[i])
    x=np.clip(x,0.,1.)
    x*=min(1.,B/max(1e-20,x@w))
    levels=np.unique(x[x>0])
    if not len(levels):return y,0.,0.,0,0
    X=x[None,:]>=levels[:,None]
    d=np.diff(np.r_[0.,levels]);cost=X@w
    H=(sp.csr_matrix(A)@(~X).T.astype(float)).T<.5
    def coeff(p):
        z=p*H
        h=z.sum(1,keepdims=True)
        return np.column_stack([h,np.maximum(0.,h-(sp.csr_matrix(A.T)@z.T).T)])
    a,e=map(coeff,P)
    weights=np.column_stack([np.full(len(levels),1.-w.sum()),np.broadcast_to(w,(len(levels),len(w)))])
    def vals(t):return np.sum(weights*phi(t*a+(1-t)*e,b,r),axis=1)
    def minval(z):
        ts=[0.,1.]
        if b>1 and r<1:ts.append(minimize_scalar(lambda t:vals(t)@z,method='bounded',bounds=(0.,1.),options={'xatol':1e-11}).x)
        t=min(ts,key=lambda t:vals(t)@z)
        return t,vals(t)@z
    t,v=minval(d)
    q=t*a+(1-t)*e;f=r+(1-r)*q
    deriv=np.ones_like(f) if b==1 else f**(b-1)+(b-1)*q*(1-r)*f**(b-2)
    der=(weights*deriv*(a-e)).sum(axis=1)
    # Preserve the derivative (including its actual sign at an endpoint).
    ans=linprog(-vals(t),A_ub=np.array([np.ones(len(levels)),cost/B]),b_ub=[1.,1.],
                A_eq=der[None,:],b_eq=[der@d],method='highs-ds',
                options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    assert ans.success
    z=np.maximum(0.,ans.x)
    _,new=minval(z)
    assert new>=v-1e-6 and (z>1.e-9).sum()<=3,(v,new,z)
    return z@H,v,new,len(levels),int(sum(z>1e-9))
if __name__=='__main__':
    out=[]
    for i,name in enumerate(names):
        edges,cnt,lens=blocks(name)
        for j,lib in enumerate(libs):
            for s in range(5):
                c,Q,w,A,groups,P=scenario(name,lib,s)
                D=collapse(cnt,groups)
                for k in keys():
                    if k[:3]!=(i,j,s):continue
                    _,_,_,b,r,cap=k
                    B=int(cap*c.sum()/100)
                    y=np.load(path(*k))['y']
                    z,before,after,old,new=sparsify(y,A,w/c.sum(),P[:2],B/c.sum(),b,r/100)
                    X=realize(z,A,D,B)
                    assert D[np.arange(len(X)),X].sum()<=B
                    v,mid,third,scan=evaluate(A,D,lens,X,P,b,r/100)
                    out.append([*k,before,after,old,new,v,mid,third])
            print(i,j,len(out),flush=True)
    pd.DataFrame(out,columns='i j seed batch repeat cap before after old new physical mid third'.split()).to_csv('atlas/compress.csv',index=False)
