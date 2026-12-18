from depth import *
from multiprocessing import Pool
from pathlib import Path
import sys
names=['pbmc3k','pbmc_10k_v3','neuron_10k_v3']
libs=['CellMarker_2024','PanglaoDB_Augmented_2021']
def path(i,j,s,b,r,beta):return f'runs/{i}-{j}-{s}-{b}-{r}-{beta}.npz'
def run(key):
    i,j,s,b,r,beta=key
    file=path(*key)
    if Path(file).exists():return
    c,Q,w,A,groups,P=scenario(names[i],libs[j],s)
    start=perf_counter()
    y,lo,hi,k=reduced(w,A,P[:2],int(c.sum()*beta/100),b,r/100,limit=320,tol=1e-4)
    sec=perf_counter()-start
    np.savez(file,y=y,lo=lo,hi=hi,k=k,sec=sec)
    print(key,round(lo,5),round(hi,5),k,round(sec,2),flush=True)
def keys():
    for b,r,beta in [(8,0,5),(1,0,5),(8,75,5),(4,0,5),(8,0,2),(8,0,10)]:
        for s in range(5):
            for i in range(3):
                for j in range(2):yield i,j,s,b,r,beta
if __name__=='__main__':
    with Pool(5) as p:list(p.imap_unordered(run,keys()))
