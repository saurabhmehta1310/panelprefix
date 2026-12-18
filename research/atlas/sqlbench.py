"""Single-thread in-memory DuckDB. Compare exact sparse triples per batch."""
import duckdb,sys
import numpy as np,pandas as pd
from time import perf_counter,thread_time
from bench import trace,names
from pathlib import Path
def build(con,tab,sql):
    start=perf_counter()
    con.execute('CREATE OR REPLACE TABLE '+tab+' AS '+sql).fetchall()
    return (perf_counter()-start)*1000
def canonical(z):
    key=z['rid'].astype('int64')*2**32+z['gid'].astype('int64')*65536+z['val']
    return np.sort(key)
def run(i,j):
    name=names[i];data=np.memmap('cache/'+name+'.bin',dtype='int32',mode='r')
    R,G,N=map(int,data[:3]);ptr=data[3:4+R];g=data[4+R:4+R+N];v=data[4+R+N:]
    assert G<=65536 and v.max()<65536 and v.min()>=0
    frame=pd.DataFrame({'rid':np.repeat(np.arange(R,dtype='int32'),np.diff(ptr)),'gid':g,'val':v},copy=False)
    con=duckdb.connect(config={'threads':1,'memory_limit':'2600MB'})
    con.register('frame',frame)
    built={'base':build(con,'base','select * from frame order by rid,gid')}
    lines=Path(f'runs/{i}-{j}.aug').read_text().splitlines()
    cutoff={k:np.fromstring(line,dtype='int32',sep=' ') for k,line in zip(['whole','flat','depth','three'],lines)}
    cutoff['colsort']=np.full(G,R);cutoff['base']=np.zeros(G,int)
    Q=[np.fromstring(line,dtype='int32',sep=' ') for line in lines[4:]]
    sizes={'base':N}
    for k in ['whole','flat','depth','three','colsort']:
        df=pd.DataFrame(dict(gid=np.arange(G,dtype='int32'),lim=cutoff[k].astype('int32')))
        con.register('ends',df)
        built[k]=build(con,k,'SELECT rid,gid,val FROM base JOIN ends USING(gid) WHERE rid<lim ORDER BY gid,rid')
        con.unregister('ends')
        sizes[k]=con.execute(f'select count(*) from {k}').fetchall()[0][0]
        if k!='colsort':assert sizes[k]<=N//20
    results=[];rng=np.random.default_rng(398)
    for seq,ids in enumerate(trace()[:13],-1):
        q=np.unique(np.concatenate([Q[x] for x in ids]))
        cond='gid IN ('+','.join(map(str,q))+')'
        ref=None
        for trial in range(2 if seq>=0 else 1):
            for tab in rng.permutation(list(cutoff)):
                stop=min(cutoff[tab][q])
                parts=[]
                if stop>0:parts.append(f'SELECT * FROM {tab} WHERE rid<{stop} AND '+cond)
                if stop<R:parts.append(f'SELECT * FROM base WHERE rid>={stop} AND '+cond)
                sql=' UNION ALL '.join(parts)
                cpu=thread_time();start=perf_counter();ans=con.execute(sql).fetchnumpy();ms=(perf_counter()-start)*1000;elapsed=(thread_time()-cpu)*1000
                z=canonical(ans)
                if ref is None:ref=z
                assert np.array_equal(z,ref)
                if seq>=0:results.append([i,j,seq,trial,tab,stop,len(z),ms,elapsed,built[tab],sizes[tab]])
    con.close()
    return results
if __name__=='__main__':
    rows=[]
    for i in range(3):
        for j in range(2):
            rows+=run(i,j)
            pd.DataFrame(rows,columns='i j seq trial method cutoff records ms cpu_ms build_ms postings'.split()).to_csv('atlas/duck.csv',index=False)
            print(i,j,len(rows),flush=True)
