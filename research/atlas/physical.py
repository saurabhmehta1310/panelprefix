"""Convert continuous solutions into actual prefixes. All caps count postings."""
from fit import *
import pandas as pd
from functools import lru_cache
def blocks(name,L=256):
    d=np.memmap('cache/'+name+'.bin',mode='r',dtype=np.int32)
    R,G,N=map(int,d[:3]);ptr=d[3:4+R];cols=d[4+R:4+R+N]
    edges=np.searchsorted(ptr,np.linspace(0,N,L+1))
    edges[-1]=R
    lens=np.diff(ptr[edges])
    cnt=np.zeros((G,L+1),dtype=np.int32)
    for k,(a,b) in enumerate(zip(ptr[edges[:-1]],ptr[edges[1:]])):
        cnt[:,k+1]=np.bincount(cols[a:b],minlength=G)
    np.cumsum(cnt,axis=1,out=cnt)
    return edges,cnt,lens
def collapse(gcnt,groups):
    order=np.concatenate(groups)
    return np.add.reduceat(gcnt[order],np.cumsum([0]+list(map(len,groups[:-1]))),axis=0,dtype=np.int32)
def realize(y,A,D,B):
    i,j=np.nonzero(A)
    x=np.zeros(A.shape[1]);np.maximum.at(x,j,y[i])
    # A single scalar keeps all group depths ordered.
    L=D.shape[1]-1
    def pack(t):return np.floor(np.minimum(1.,t*x)*L+1e-10).astype(int)
    def valid(s):return D[np.arange(len(s)),s].sum()<=B
    lo,hi=0.,1.
    while valid(pack(hi)) and hi<1e6:lo,hi=hi,2*hi
    for z in range(34):
        mid=(lo+hi)*.5
        if valid(pack(mid)):lo=mid
        else:hi=mid
    return pack(lo)
def evaluate(A,D,lens,X,P,b,r):
    i,j=np.nonzero(A)
    q=np.full(len(A),len(lens),int)
    np.minimum.at(q,i,X[j])
    ends=np.unique(q[q>0]);starts=np.r_[0,ends[:-1]].astype(int)
    if not len(ends):return (0.,)*4
    N=lens.sum()
    mass=np.r_[0,lens.cumsum()]
    total=(mass[ends]-mass[starts])/N
    dg=(D[:,ends]-D[:,starts]).T/N
    mask=q[None,:]>=ends[:,None]
    # F(h) times total, minus accessed lists in exactly this row interval.
    w=np.column_stack([total-dg.sum(axis=1),dg])
    A0=sp.csr_matrix(A.T)
    def coeff(p):
        active=mask*p
        h=active.sum(axis=1,keepdims=True)
        return np.column_stack([h,np.maximum(0.,h-(A0@active.T).T)])
    a,e,f=map(coeff,P)
    def val(t):return np.sum(w*phi(t*a+(1-t)*e,b,r))
    T=[0.,1.]
    if b>1 and r<1:T.append(minimize_scalar(val,method='bounded',bounds=(0,1)).x)
    m=min(T,key=val)
    return val(m),val(.5),np.sum(w*phi(f,b,r)),worst(mass[q]/N,P[:2],b,r)[0]
def evaluate_case(k,mat,cat,sol):
    idx,lib,s,b,r,beta=k
    c,Q,w,A,groups,P=cat
    C=c.sum();B=int(C*beta/100)
    edges,gcnt,lens=mat
    D=collapse(gcnt,groups)
    assert np.array_equal(D[:,-1],w)
    L=len(lens)
    old,ub,_,_=plans(w,A,P[:2],B)
    fit=np.load(path(*k))
    X={'whole':old['envelope'].astype(int)*L,'flat':realize(np.ones(len(Q)),A,D,B),
       'depth':realize(fit['y'],A,D,B)}
    result=[]
    for label,x in X.items():
        used=int(D[np.arange(len(x)),x].sum())
        assert used<=B
        v,mid,third,scan=evaluate(A,D,lens,x,P,b,r/100)
        result.append([*k,label,used,B,v,mid,third,scan,phi(ub,b,r/100),float(fit['lo']),float(fit['hi']),int(fit['k']),float(fit['sec'])])
    if b==8 and r==0 and beta==5 and '--keep' not in sys.argv:
        with open(f'runs/{idx}-{lib}-{s}.plan','w') as file:
            for x in X.values():
                stop=np.zeros(len(c),int)
                for g,d in zip(groups,x):stop[g]=edges[d]
                print(*stop,file=file)
            for q in Q:print(*q,file=file)
    return result
fields='i j seed batch repeat cap policy postings budget worst midpoint unseen scan whole_bound fit_lb fit_ub iterations fit_sec'.split()
def run(part=False):
    out=[]
    for i,name in enumerate(names):
        mat=blocks(name)
        for j,l in enumerate(libs):
            for s in range(5):
                cat=scenario(name,l,s)
                for k in keys():
                    if k[:3]!=(i,j,s):continue
                    if part and not Path(path(*k)).exists():continue
                    out+=evaluate_case(k,mat,cat,None)
    z=pd.DataFrame(out,columns=fields)
    z.to_csv('atlas/depth.csv',index=False)
    print(z.groupby(['batch','repeat','cap','policy'])[['worst','midpoint','unseen','scan','whole_bound','fit_ub']].median().round(4))
    d=z.query("repeat==0 and batch==8 and cap==5")
    print(d.groupby(['j','policy'])[['worst','midpoint','unseen','scan','whole_bound']].median().round(4))
    print('beyond whole bound:',sum((d.policy=='depth')&(d.worst>d.whole_bound+1e-6)))
if __name__=='__main__':run('--partial' in sys.argv)
