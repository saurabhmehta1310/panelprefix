from compress import *
def run():
    out=[]
    for i,name in enumerate(names):
        edges,cnt,lens=blocks(name)
        for j,lib in enumerate(libs):
            for s in range(5):
                c,Q,w,A,groups,P=scenario(name,lib,s)
                D=collapse(cnt,groups)
                B=c.sum()//20
                y=np.load(path(i,j,s,8,0,5))['y']
                z,*_=sparsify(y,A,w/c.sum(),P[:2],B/c.sum(),8,0)
                # Permute blocks in a fixed order defined by catalogue density.
                delta=np.diff(D,axis=1)
                den=delta.sum(0)/lens
                rng=np.random.default_rng(186)
                for label,order in [('native',np.arange(256)),('dense',np.argsort(-den,kind='stable')),('sparse',np.argsort(den,kind='stable')),('shuffle',rng.permutation(256))]:
                    D2=np.column_stack([np.zeros(len(D),int),delta[:,order].cumsum(axis=1)])
                    for method,u in [('three',z),('depth',y),('flat',np.ones(len(y)))]:
                        X=realize(u,A,D2,B)
                        v,mid,third,sc=evaluate(A,D2,lens[order],X,P,8,0.)
                        out.append([i,j,s,method,label,v,mid,third,sc])
                        if method=='three' and label=='native' and s==0:
                            stop=np.zeros(len(c),int)
                            for g,d in zip(groups,X):stop[g]=edges[d]
                            plan=Path(f'runs/{i}-{j}-0.plan').read_text().splitlines()
                            plan.insert(3,' '.join(map(str,stop)))
                            Path(f'runs/{i}-{j}.aug').write_text('\n'.join(plan)+'\n')
            print(i,j,flush=True)
    pd.DataFrame(out,columns='i j seed method order worst mid third scan'.split()).to_csv('atlas/orders.csv',index=False)
if __name__=='__main__':run()
