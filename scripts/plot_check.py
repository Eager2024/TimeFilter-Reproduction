import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from statistics import mean
E=Path(__file__).resolve().parents[1]/'04_实验记录'
rows=list(csv.DictReader((E/'audit_130.csv').open(encoding='utf-8-sig')))
def v(w,t,s,n):
 r,=[x for x in rows if x['source']==w and x['dataset']=='ETTh1' and x['method']==n and x['T']==str(t) and x['seed']==str(s) and x['L']=='96']
 return float(r['mse'])
fig,axes=plt.subplots(1,2,figsize=(10,4.5),sharey=True)
for ax,t in zip(axes,[96,192]):
 for i,(w,c) in enumerate(zip('ACD',['#155875','#d18633','#35866f'])):
  y=[v(w,t,s,'no_filter')-v(w,t,s,'TimeFilter') for s in range(2021,2024)]
  ax.bar([x+(i-1)*.24 for x in range(3)],y,width=.215,label=w,color=c)
 ax.axhline(0,color='#36404a',lw=.9)
 ax.set_xticks(range(3),['2021','2022','2023'])
 ax.set_title(f'Horizon {t}',loc='left',weight='bold')
 ax.set_xlabel('Seed')
 ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('MSE without filter − full model')
axes[1].legend(ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,1.26))
fig.suptitle('ETTh1   /   Filter ablation by seed',x=.09,ha='left',weight='bold',fontsize=15)
fig.subplots_adjust(left=.11,right=.98,bottom=.21,top=.78,wspace=.12)
fig.text(.11,.035,'Positive values favor TimeFilter. The sign reverses for seed 2022 in all three runs.',fontsize=10)
for ext in ['png','pdf']:fig.savefig(E/'figures'/('fig4b_seed_comparison.'+ext),dpi=240)
