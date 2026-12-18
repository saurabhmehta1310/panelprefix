"""Independent checks on tiny instances, including heterogeneous row blocks."""
from compress import *
import itertools
rng=np.random.default_rng(20061)
count=0
for it in range(160):
    n,g,L=4,6,5
    A=rng.integers(2,size=(n,g))
    A[:,0]=1
    A=A[:,A.sum(0)>0];g=A.shape[1]
    D=rng.integers(0,10,size=(g,L))
    lengths=D.sum(axis=0)+rng.integers(1,5,size=L)
    D=np.column_stack([np.zeros(g,int),D.cumsum(1)])
    X=rng.integers(0,L+1,g)
    p=rng.dirichlet(np.ones(n))
    b=1+it%4;r=[0.,.35,.75,1.][(it//4)%4]
    P=np.stack([p,p,p])
    vals=evaluate(A,D,lengths,X,P,b,r)
    y=np.array([X[row>0].min() for row in A])
    mass=np.r_[0,lengths.cumsum()]
    net=covered=0.
    for q in itertools.product(range(n),repeat=b):
        count+=1
        prob=p[q[0]]
        for a,c in zip(q,q[1:]):prob*=r*int(a==c)+(1-r)*p[c]
        union=A[list(q)].max(axis=0)>0
        h=min(X[union])
        covered+=prob*mass[h]/mass[-1]
        net+=prob*(mass[h]-D[union,h].sum())/mass[-1]
    assert np.allclose(vals,[net,net,net,covered],atol=1e-12,rtol=0)
    u=mass[y]/mass[-1]
    assert abs(cut(u,p,b,r)@u-covered)<1e-12
    a=rng.random(n)
    assert cut(u,p,b,r)@a+1e-12>=cut(a,p,b,r)@a
print(count,'ordered sequences and 160 oracle checks passed')
for it in range(40):
    n,g=4,6
    A=rng.integers(2,size=(n,g));A[:,0]=1;A=A[:,A.sum(0)>0]
    g=A.shape[1]
    w=rng.dirichlet(np.ones(g+1))[:g]
    B=.4*w.sum();P=rng.dirichlet(np.ones(n),size=2)
    b=1+it%4;r=[0.,.75][it%2]
    y,lo,hi,k=reduced(w,A,P,B,b,r,tol=1e-6)
    assert hi-lo<2.e-6
    z,v,new,old,nz=sparsify(y,A,w,P,B,b,r)
    assert nz<=3 and new+1e-6>=v
    # Independent finite LP on ALL column subsets and a grid of 101 mixtures.
    S=np.array(list(itertools.product([0.,1.],repeat=g)))
    hit=(A@(1-S.T)<.5)
    T=np.linspace(0,1,101)[:,None]
    H=(T*P[0]+(1-T)*P[1])@hit
    M=np.vstack([np.r_[S@w,0.],np.column_stack([-phi(H,b,r),np.ones(len(T))])])
    res=linprog(np.r_[np.zeros(len(S)),-1],A_ub=M,b_ub=np.r_[B,np.zeros(len(T))],
                A_eq=np.r_[np.ones(len(S)),0.][None,:],b_eq=[1.])
    assert res.success
    # A discrete minimization grid is optimistic. Its nearest point is within .005.
    assert lo<=-res.fun+1e-6 and -res.fun<=hi+b*.005+1e-6
print('40 small full-subset LP comparisons passed')
