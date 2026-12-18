"""Fetch only selected public inputs into a new working copy. Never redistribute them."""
import hashlib,subprocess
from pathlib import Path
digests={s.split()[1]:s.split()[0] for s in Path('sha256.txt').read_text().splitlines()}
for filename,digest in digests.items():
    f=Path(filename)
    if filename.endswith('.gmt'):
        url='https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName='+f.stem
    else:
        name=f.name.split('_filter')[0]
        version='1.1.0' if name=='pbmc3k' else '3.0.0'
        url=f'https://cf.10xgenomics.com/samples/cell-exp/{version}/{name}/'+f.name
    print(filename,url,flush=True)
    f.parent.mkdir(exist_ok=True)
    if not f.exists():
        tmp=f.with_suffix(f.suffix+'.part')
        subprocess.run(['curl','--retry','2','-fLsS',url,'-o',str(tmp)],check=True)
    else:tmp=f
    with tmp.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=digest:
            raise SystemExit('Input changed or damaged. Check its provenance before using it: '+filename)
    if f!=tmp:tmp.rename(f)
