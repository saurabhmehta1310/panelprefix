"""All reporting units and denominators for the depth paper."""
import numpy as np,pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
folder=Path('atlas')
def read(file):return pd.read_csv(folder/(file+'.csv'))
k='i j seed batch repeat cap'.split()
D=read('depth')
assert len(D)==540 and (D.postings<=D.budget).all()
w=D.pivot(index=k,columns='policy',values='worst').reset_index()
z=w.merge(D.query('policy=="depth"').drop(columns=['policy','worst']),on=k,validate='1:1').merge(read('compress'),on=k,validate='1:1')
assert len(z)==180 and z.new.max()<=3 and (z.after>=z.before-1e-6).all()
s=z.query('batch==8 and repeat==0 and cap==5').copy()
cols=['whole','whole_bound','flat','depth','physical']
print('conditions, net savings %')
print((100*z.groupby(['batch','repeat','cap'])[cols].median()).round(3))
print((100*s.groupby('j')[cols].median()).round(4))
print('audited and short layouts vs whole bound',sum(s.depth>s.whole_bound+1e-6),sum(s.physical>s.whole_bound+1e-6))
gap=s.physical-s[['whole','flat']].max(axis=1)
print('three vs better baseline',sum(gap>1e-6),sum(gap< -1e-6),gap.median(),gap.mean(),gap.min(),gap.max())
print('nominal and third',s.third.median(),D.query('batch==8 and repeat==0 and cap==5').groupby('policy').unseen.median())
print('regions',z.new.value_counts(),z.old.median(),'physical change', (z.physical-z.depth).describe())
print('cut cap',sum(z.iterations==320),'gap', (z.fit_ub-z.fit_lb).median(),(z.fit_ub-z.fit_lb).max(),'seconds',z.fit_sec.median(),z.fit_sec.max())
o=read('orders').query('method=="three"').pivot(index=['i','j','seed'],columns='order',values='worst')
assert np.allclose(o.native.to_numpy(),s.sort_values(['i','j','seed']).physical)
print(o.median(),(o.max(axis=1)-o.min(axis=1)).describe())
passes=read('sweep').groupby(['batch','policy']).saved.median().unstack()
print('passes',passes)
colors=['#52647a','#cc692d','#00716d']
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
fig,ax=plt.subplots(1,2,figsize=(8.25,2.95),gridspec_kw={'width_ratios':[1,1]})
for a in ax:
    a.set_axisbelow(True);a.grid(axis='y',color='#dce6e9');a.tick_params(length=0);a.set_ylim(0,85)
left=z.query('cap==5 and repeat==0').groupby('batch').median(numeric_only=True)
for a,r,x,labels,title in [(ax[0],left,[1,4,8],['1','4','8'],'Fitted demand'),(ax[1],passes,[1,4,8,16,32],['1','4','8','16','32'],'One pass in catalogue order')]:
    for col,l,c,marker in zip(['whole','flat','physical' if a==ax[0] else 'three'],['Whole columns','Uniform prefix','Three layers'],colors,['s','^','o']):
        a.plot(range(len(x)),r.loc[x,col]*100,label=l,lw=1.8,marker=marker,ms=5,color=c)
    a.set_xticks(range(len(x)),labels);a.set_xlabel('Requests per batch');a.set_title(title,loc='left',weight='bold',fontsize=10)
ax[0].set_ylabel('Median scan work saved (%)')
fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',frameon=False,ncol=3)
fig.tight_layout(rect=[0,0,1,.88]);fig.savefig(folder/'contrast.pdf')
fig,ax=plt.subplots(figsize=(8.25,1.83))
ax.axis('off');ax.set_xlim(-1.3,10.2);ax.set_ylim(-.6,3.75)
for j,(lab,x) in enumerate([('A',8),('B',3),('C',5)]):
    y=2.35-j*.88
    ax.text(-.2,y+.35,lab,ha='right',va='center',weight='bold')
    for left,right,clr in [(0,x,'#00716d'),(x,10,'#e3e9ed')]:ax.add_patch(Rectangle((left,y),right-left,.7,fc=clr))
    ax.text(.16,y+.34,'indexed',va='center',color='white',fontsize=8)
ax.axvline(5,ymin=.23,ymax=.87,color='#bc521d',lw=1.6,ls='--')
ax.text(2.4,3.4,'Collect A and C from lists',ha='center',weight='bold',color='#006962')
ax.text(7.5,3.4,'Scan remaining rows once',ha='center',weight='bold',color='#a94717')
ax.text(5,-.30,'Common cutoff for a batch requesting A and C',ha='center',fontsize=8)
fig.tight_layout(pad=.1);fig.savefig(folder/'layout.pdf')
def timing(file,base,methods,expect):
    raw=read(file)
    if len(raw)!=expect:print(file,'incomplete',len(raw));return
    assert raw.groupby(['i','j','seq'])[('records' if file=='duck' else 'returned')].nunique().max()==1
    print(file,'size',len(raw))
    if file=='bench':
        print('build ms',raw.groupby('method').build_ms.median())
        print('extra storage ratio',raw.query("method=='three'").groupby(['i','j']).bytes.first()/raw.query("method=='full'").groupby(['i','j']).bytes.first())
    for label,frame in [('mid',raw[raw.seq<24]),('third',raw[raw.seq>=24])]:
        if frame.empty:continue
        v=frame.groupby(['i','j','seq','method']).ms.median().groupby(['i','j','method']).sum().unstack()
        result=1-v.div(v[base],axis=0)
        print(file,label,'baseline totals',v[base].round(1).tolist())
        print((result[methods]*100).round(2));print('median', (100*result[methods].median()).round(3))
        result.to_csv(folder/f'{file}-{label}.csv')
timing('bench','scan',['whole','flat','depth','three','full'],3888)
timing('duck','base',['whole','flat','depth','three','colsort'],864)
