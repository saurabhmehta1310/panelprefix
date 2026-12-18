"""Run from the reproduction root. Data stay local. Outputs contain no gene names."""
import numpy as np, pandas as pd
from pathlib import Path
from scipy import sparse as sp
from scipy.optimize import linprog,minimize_scalar
from time import perf_counter
from collections import defaultdict
here=Path('atlas')
def workload(name,lib):
    c=np.load('cache/'+name+'.npy')
    d=defaultdict(list)
    for i,g in enumerate(Path('cache/'+name+'.symbols').read_text().splitlines()):
        if c[i]:d[g].append(i)
    panels=[]
    for line in open(lib+'.gmt'):
        gs=line.strip().split('\t')[2:]
        p=tuple(sorted(set(i for g in gs for i in d.get(g.upper(),[]))))
        if len(p)>=5:panels.append(p)
    panels=sorted(set(panels))
    take=np.random.default_rng(710).choice(len(panels),128,replace=False)
    Q=[panels[i] for i in take]
    return c,Q,len(panels)

def group(c,Q):
    cross=defaultdict(list)
    for j,q in enumerate(Q):
        for i in q:cross[i].append(j)
    by=defaultdict(list)
    for i,cols in cross.items():by[tuple(cols)].append(i)
    groups=list(by.values())
    w=np.array([c[ii].sum() for ii in groups])
    A=np.zeros((len(Q),len(groups)),dtype=float)
    for i,cols in enumerate(by):A[list(cols),i]=1
    return w,A,groups

def lp(w,A,P,B):
    n,m=A.shape
    row,col=np.nonzero(A);k=len(row)
    edge=sp.coo_matrix((np.tile([-1.,1.],k),(np.repeat(np.arange(k),2),np.stack([col,m+row],1).ravel())),shape=(k,m+n+1))
    C=sp.vstack([edge,sp.csr_matrix(np.r_[w/B,np.zeros(n+1)][None,:]),sp.hstack([sp.csr_matrix((2,m)),-sp.csr_matrix(P),np.ones((2,1))])],format='csr')
    obj=np.r_[np.zeros(n+m),-1]
    res=linprog(obj,A_ub=C,b_ub=np.r_[np.zeros(k),1,0,0],bounds=(0,1),method='highs')
    assert res.success
    return -res.fun,res.x[m:m+n]

def plans(w,A,P,B):
    rows=[np.flatnonzero(row) for row in A]
    def cover(S):return A@(1.-S)<0.5
    def greedy(price,order=None):
        S=np.zeros(len(w),bool);left=B
        rem=A@w
        for j in range(len(A)):
            if order is None:
                avail=(rem>0)&(rem<=left)
                if not np.any(avail):break
                k=np.argmax(np.where(avail,price/np.maximum(1,rem),-1.))
            else:k=order[j]
            if rem[k]>left or rem[k]==0: continue
            add=rows[k][~S[rows[k]]]
            left-=int(rem[k]);S[add]=True
            rem-=A[:,add]@w[add]
        return S
    tick=perf_counter()
    ub,y=lp(w,A,P,B)
    t1=perf_counter()
    pool=[greedy(t*P[0]+(1-t)*P[1]) for t in np.linspace(0,1,11)]
    mean=P.mean(axis=0)
    cand=greedy(mean,np.lexsort((-mean/np.maximum(1,A@w),-np.round(y,8))))
    pool.append(cand)
    score=lambda s:(min(P@cover(s)),mean@cover(s),-w@s)
    pick=max(pool,key=score)
    t2=perf_counter()
    return {'first':pool[10],'pooled':pool[5],'LPorder':cand,'envelope':pick},ub,t1-tick,t2-tick

def phi(x,b,r): return x*(r+(1-r)*x)**(b-1)
def savings(w,A,P,S,b,r):
    hits=A@(1.-S)<.5
    prob=P[:,hits].sum(axis=1)
    marginal=P[:,hits]@A[hits,:]
    # Terms for unused features collapse into the first coefficient.
    z=np.column_stack([prob,np.maximum(0,prob[:,None]-marginal[:,S])])
    coeff=np.r_[1-w@S,w[S]]
    def f(t):return phi(t*z[0]+(1-t)*z[1],b,r)@coeff
    a=min(f(0.),f(1.))
    return min(a,minimize_scalar(f,bounds=(0.,1.),method='bounded').fun),a,min(prob)

def main():
    result=[];infos=[]
    for name in ['pbmc3k','pbmc_10k_v3','neuron_10k_v3']:
        for lib in ['PanglaoDB_Augmented_2021','CellMarker_2024']:
            print(name,lib,flush=True)
            c,Q,available=workload(name,lib)
            w,A,groups=group(c,Q); C=int(c.sum())
            infos.append([name,lib,len(c),C,available,len(groups),sum(map(len,groups)),np.median(list(map(len,Q))),w.sum()/C])
            for seed in range(5):
                rng=np.random.default_rng(2000+seed)
                P=np.array([rng.permutation(np.arange(1,129,dtype=float))**-1.1 for _ in range(2)])
                P/=P.sum(axis=1,keepdims=True)
                for beta in [.02,.05,.1]:
                    B=int(C*beta)
                    sol,ub,lt,tt=plans(w,A,P,B)
                    # Rank individual columns by occurrence probability per posting.
                    pop=np.zeros(len(c))
                    for q,mass in zip(Q,P.mean(0)):pop[list(q)]+=mass
                    ix=np.argsort(-pop/np.maximum(c,1),kind='stable')
                    used=np.zeros(len(c),bool);left=B
                    for ixj in ix:
                        if pop[ixj]==0:break
                        if c[ixj]<=left:used[ixj]=True;left-=c[ixj]
                    sol['popularity']=np.array([used[g].all() for g in groups])
                    # Incomplete groups can be discarded at no cost to the hit set.
                    if seed==0 and beta==.05:
                        with open(f'cache/{name}_{lib}.plan','w') as f:
                            print(' '.join(map(str,sorted(i for g,s in zip(groups,sol['envelope']) if s for i in g))),file=f)
                            for q in Q:print(' '.join(map(str,q)),file=f)
                    for method,S in sol.items():
                        assert w@S<=B
                        for b,r in [(1,0.),(2,0.),(4,0.),(8,0.),(4,.75),(8,.75)]:
                            lo,end,p=savings(w/C,A,P,S,b,r)
                            assert p<=ub+1e-6 and lo>=(1-beta)*phi(p,b,r)-1e-9 and lo<=phi(p,b,r)+1e-9
                            result.append([name,lib,seed,beta,method,b,r,w@S/C,p,ub,lo,end,phi(ub,b,r),lt,tt])
            pd.DataFrame(result,columns='matrix library seed budget method batch persistence size robust_hit lp_hit savings endpoint_min upper lp_sec design_sec'.split()).to_csv(here/'design.csv',index=False)
            pd.DataFrame(infos,columns='matrix library features nnz eligible groups union_columns median_width union_fraction'.split()).to_csv(here/'data.csv',index=False)
if __name__=='__main__':main()
