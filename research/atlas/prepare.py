import gzip,glob,tarfile,io,pathlib
import numpy as np
from scipy.io import mmread
from threadpoolctl import threadpool_limits
base=pathlib.Path('cache')
base.mkdir(exist_ok=True)
for filename in sorted(glob.glob('*matri*.tar.gz')):
    name=filename.split('_filter')[0]
    print(name, flush=True)
    with tarfile.open(filename,'r:gz') as ar:
        for ent in ar:
            if not ent.isfile():continue
            f=ar.extractfile(ent)
            if ent.name.endswith('.gz'):f=gzip.GzipFile(fileobj=f)
            if 'matrix.mtx' in ent.name:
                with threadpool_limits(limits=3): mat=mmread(io.BytesIO(f.read())).T.tocsr()
                mat.sum_duplicates()
                mat.eliminate_zeros()
                mat.sort_indices()
            if 'features.tsv' in ent.name or 'genes.tsv' in ent.name:
                genes=[r.decode().split('\t')[1].strip().upper() for r in f]
    assert mat.shape[1]==len(genes) and mat.max()<2**31
    costs=np.bincount(mat.indices,minlength=len(genes))
    print(mat.shape,mat.nnz,flush=True)
    np.save(base/(name+'.npy'),costs)
    (base/(name+'.symbols')).write_text('\n'.join(genes))
    with open(base/(name+'.bin'),'wb') as f:
        for x in [[*mat.shape,mat.nnz], mat.indptr,mat.indices,mat.data]:
            np.asarray(x,dtype=np.int32).tofile(f)
    del mat
