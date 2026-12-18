from fit import *
import pandas as pd,subprocess
def trace():
    P=np.random.default_rng(2000)
    probs=np.array([P.permutation(np.arange(1,129,dtype=float))**-1.1 for k in range(3)])
    probs/=probs.sum(1,keepdims=True)
    rng=np.random.default_rng(27519)
    return np.vstack([rng.choice(128,(25,8),p=probs[:2].mean(0)),rng.choice(128,(12,8),p=probs[2])])
if __name__=='__main__':
    np.savetxt('runs/trace',trace(),fmt='%d')
    results=[]
    for i,name in enumerate(names):
        for j in range(2):
            plan=f'runs/{i}-{j}.aug'
            with open('runs/times','w') as f:
                subprocess.run(['./bench','cache/'+name+'.bin',plan,'runs/trace'],stdout=f,check=True)
            z=pd.read_csv('runs/times');z['i']=i;z['j']=j
            results.append(z);pd.concat(results).to_csv('atlas/bench.csv',index=False)
            print(i,j,len(z),flush=True)
