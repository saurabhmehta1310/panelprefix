"""Audit the archived paper. Wall times are expected to differ on a new machine."""
from pathlib import Path
import numpy as np,pandas as pd
from re import findall
a=Path('atlas')
import json
expected=json.loads(Path('expected.json').read_text())
def table(prefix,values):
    printed=expected[prefix]
    target=[float(f'{100*v:.2f}') for v in values]
    assert printed==target,(prefix,printed,target)
d=pd.read_csv(a/'depth.csv');s=pd.read_csv(a/'compress.csv')
assert len(d)==540 and len(s)==180 and (d.postings<=d.budget).all()
for (b,r,c),g in d.groupby(['batch','repeat','cap']):
    q=s[(s.batch==b)&(s.repeat==r)&(s.cap==c)]
    assert len(q)==30
    z=g.groupby('policy').worst.median()
    table(f'{c} & {b} & '+('.75' if r else '0')+' &',[z.whole,g.whole_bound.median(),z.flat,z.depth,q.physical.median()])
k=['i','j','seed']
h=d.query('batch==8 and repeat==0 and cap==5')
v=h.pivot(index=k,columns='policy',values='worst')
x=s.query('batch==8 and repeat==0 and cap==5').set_index(k).sort_index().physical
gap=x-v[['flat','whole']].max(axis=1)
assert len(x)==30 and sum(x>h.groupby(k).whole_bound.first()+1e-6)==22
assert sum(gap>1e-6)==17 and gap.min()>=-1e-6
assert np.allclose([gap.median(),gap.mean(),gap.max()],[.0026,.0249,.1864],atol=.00005)
assert (s.after>=s.before-1e-6).all()
assert s.new.value_counts().to_dict()=={3:106,2:38,1:36}
def times(file,base,methods,ntrials,nseq):
    f=pd.read_csv(a/file)
    assert len(f)==6*(len(methods)+1)*ntrials*nseq
    assert f.groupby(['i','j','seq','method']).size().eq(ntrials).all()
    assert f.groupby(['i','j','seq'])['records' if base=='base' else 'returned'].nunique().max()==1
    for key,raw in f.groupby(f.seq<24):
        v=raw.groupby(['i','j','seq','method']).ms.median().groupby(['i','j','method']).sum().unstack()
        values=(1-v.div(v[base],axis=0))[methods].median()
        name='DuckDB midpoint' if base=='base' else ('C++ midpoint' if key else 'C++ third law')
        table(name+' &',values)
    return f
f=times('bench.csv','scan',['whole','flat','depth','three','full'],3,36)
g=times('duck.csv','base',['whole','flat','depth','three','colsort'],2,12)
# Both implementations ran the same first twelve midpoint batches.
assert f[f.seq<12].groupby(['i','j','seq']).returned.first().equals(g.groupby(['i','j','seq']).records.first())
for method in ['whole','flat','depth','three']:
    l=f[(f.seq<12)&(f.method==method)].groupby(['i','j','seq']).rows_skipped.first()
    r=g[g.method==method].groupby(['i','j','seq']).cutoff.first()
    assert l.equals(r)
print('Tables 3 and 4, case counts, cross-engine cardinalities and cutoff checks passed.')
