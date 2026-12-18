"""Catalogue-wide passes without a fitted popularity law."""
from physical import *
from pathlib import Path
from collections import defaultdict
res=[]
for i,name in enumerate(names):
    edges,D,lens=blocks(name);mass=np.r_[0,lens.cumsum()]
    c=np.load('cache/'+name+'.npy')
    sym=defaultdict(list)
    for k,g in enumerate(Path('cache/'+name+'.symbols').read_text().splitlines()):
        if c[k]>0:sym[g].append(k)
    for j,lib in enumerate(libs):
        ordered={}
        for line in open(lib+'.gmt'):
            p=tuple(sorted({n for g in line.strip().split('\t')[2:] for n in sym.get(g.upper(),[])}))
            if len(p)>=5:ordered.setdefault(p,len(ordered))
        z=Path(f'runs/{i}-{j}.aug').read_text().splitlines()
        panels=[tuple(map(int,line.split())) for line in z[4:]]
        assert len(panels)==len(set(panels))==128
        panels.sort(key=ordered.__getitem__)
        for b in [1,4,8,16,32]:
            batches=[np.unique(np.concatenate(panels[k:k+b])) for k in range(0,128,b)]
            for label,line in zip(['whole','flat','depth','three'],z[:4]):
                end=np.searchsorted(edges,np.fromstring(line,dtype=int,sep=' '))
                v=[]
                for q in batches:
                    r=end[q].min()
                    v.append((mass[r]-D[q,r].sum())/mass[-1])
                res.append([i,j,b,label,len(v),np.mean(v)])
t=pd.DataFrame(res,columns='i j batch policy batches saved'.split())
t.to_csv('atlas/sweep.csv',index=False)
print(t.groupby(['batch','policy']).saved.median().unstack().round(4))
