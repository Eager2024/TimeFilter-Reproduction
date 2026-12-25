"""Run from project root: python ../evaluation/analyze.py [--require-all]."""
import argparse, csv, hashlib, json
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path('outputs')
OUT.mkdir(exist_ok=True)
NAMES=['TimeFilter','no_filter','no_loss','DLinear']
LABEL=['TimeFilter','w/o Filter','w/o MoE loss','DLinear']
COL=['#096B75','#DB7333','#8266AB','#5276AC']
H=[96,192,336,720]
PAPER={
 'TimeFilter':[(.370,.394),(.413,.420),(.450,.440),(.448,.457),(.420,.428)],
 'no_filter':[(.379,.398),(.431,.429)],
 'no_loss':[(.374,.394),(.421,.423)],
 'DLinear':[(.397,.412),(.446,.441)]}
CHANNELS='HUFL HULL MUFL MULL LUFL LULL OT'.split()
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9FAFB9',
                     'axes.titleweight':'bold','text.color':'#153544','axes.labelcolor':'#153544',
                     'font.family':'DejaVu Sans','font.size':10,'figure.dpi':110})

def table(name,rows):
    if not rows:return
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def save(fig,name):
    fig.tight_layout()
    fig.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight')
    plt.close(fig)

def heat(ax,a,xt,yt,title,fmt='.3f',vmax=None):
    high=vmax or a.max()
    ax.imshow(a,aspect='auto',cmap='PuBuGn',vmin=0,vmax=high)
    ax.set(xticks=range(len(xt)),xticklabels=xt,yticks=range(len(yt)),yticklabels=yt)
    ax.set_title(title,pad=14)
    for (i,j),v in np.ndenumerate(a):
        ax.text(j,i,format(v,fmt),ha='center',va='center',color='white' if v>.58*high else '#153544')

def verify(d,meta,z,sha):
    h=meta['h']
    expected=(2881-h,h,7)
    if meta['data_sha256']!=sha or meta['n']!=expected[0]:raise ValueError(f'{d}: data mismatch')
    p,y=[np.load(d/(key+'.npy'),mmap_mode='r') for key in ['pred','true']]
    if p.shape!=expected or y.shape!=expected or not np.isfinite(p).all():raise ValueError(f'{d}: invalid array')
    ref=np.lib.stride_tricks.sliding_window_view(z[11520:14400],h,axis=0).swapaxes(1,2)
    if not np.allclose(y,ref,rtol=1e-5,atol=1e-6):raise ValueError(f'{d}: misaligned target')
    error=p.astype(float)-y
    scores=np.array([np.mean(error**2),np.mean(abs(error))])
    if not np.allclose(scores,[meta['mse'],meta['mae']],rtol=1e-5):raise ValueError(f'{d}: log mismatch')
    return scores,error

def summarize(groups):
    rows=[]
    for (name,h),runs in groups.items():
        arr=np.stack(list(runs.values()))
        ref=PAPER[name][(H+['Avg']).index(h)]
        r=dict(model=name,h=h,n=len(arr),seeds=' '.join(map(str,sorted(runs))))
        for j,key in enumerate(['mse','mae']):
            a=arr[:,j];delta=a.mean()-ref[j]
            r.update({key:a.mean(),key+'_sd':a.std(ddof=1) if len(a)>1 else '',
                      key+'_paper':ref[j],key+'_delta':delta,key+'_abs_delta':abs(delta)})
        rows.append(r)
    return rows

def bars(groups):
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharey='row')
    for j,key in enumerate(['MSE','MAE']):
        for col,h in enumerate([96,192]):
            ax=axes[j,col]
            ax.set_title(f'{h} h forecast   /   {key}',loc='left')
            for i,n in enumerate(NAMES):
                runs=groups.get((n,h),{})
                if not runs:continue
                vals=np.stack(list(runs.values()))[:,j]
                sd=vals.std(ddof=1) if len(vals)>1 else 0
                ax.bar(i,vals.mean(),color=COL[i],width=.62,yerr=sd,capsize=4)
                ax.text(i,max(vals.mean()+sd,PAPER[n][col][j])+.019,f'{vals.mean():.3f}',ha='center')
                ax.plot([i-.36,i+.36],[PAPER[n][col][j]]*2,color='#142435',ls='--',lw=1.6)
            ax.set_xticks(range(4),[f'{l}\nn={len(groups.get((n,h),{}))}' for n,l in zip(NAMES,LABEL)],fontsize=9)
            ax.set_ylim(0,max(.57,ax.get_ylim()[1]*1.08))
    fig.suptitle('ETTh1   |   Test errors across seeds    •    whiskers: sample SD    •    dashed: paper',fontsize=14)
    save(fig,'01_comparison')

def main(require=False):
    data=Path('data/ETTh1.csv')
    sha=hashlib.sha256(data.read_bytes()).hexdigest()
    with data.open(encoding='utf-8-sig') as f:
        rd=csv.reader(f);assert next(rd)[1:]==CHANNELS
        dates=np.array([r[0] for r in rd],dtype='datetime64[m]')
    assert (np.diff(dates)==np.timedelta64(60,'m')).all()
    x=np.loadtxt(data,delimiter=',',skiprows=1,usecols=range(1,8))
    mu=x[:8640].mean(0);std=x[:8640].std(0)
    z=((x-mu)/std).astype('float32')
    groups=defaultdict(dict);curves={};detail=[];records=[];errs={};channel=[]
    for file in sorted(Path('runs').glob('*/*/*/run.json')):
        m=json.loads(file.read_text());n,h,s=m['model'],m['h'],m['seed']
        if s in groups[n,h] or list(file.parts[-4:-1])!=[n,str(h),str(s)]:raise ValueError(file)
        scores,e=verify(file.parent,m,z,sha)
        groups[n,h][s]=scores
        records.append({k:m[k] for k in ('model','h','seed','n','mse','mae','seconds','ms_step','peak_mib','date')})
        for day in range(h//24):
            ot=e[:,day*24:(day+1)*24,-1]*std[-1]
            detail.append(dict(model=n,h=h,seed=s,day=day+1,ot_mae=float(abs(ot).mean()),ot_bias=float(ot.mean())))
        for ch,v in zip(CHANNELS,abs(e).mean((0,1))):
            channel.append(dict(model=n,h=h,seed=s,channel=ch,mae=v))
        if h==96 and s==2021:
            curves[n]=e[0,:,-1]*std[-1]+x[11520:11616,-1]
            errs[n]=e[:,:,-1]*std[-1]
    if not records:raise SystemExit('No completed runs.')
    if require:
        expected={(n,h,s) for n in NAMES for h in (H if n=='TimeFilter' else H[:2]) for s in range(2021,2024)}
        if expected!={(n,h,s) for (n,h),a in groups.items() for s in a}:raise ValueError('Incomplete grid')
    paired=[]
    for n in NAMES[1:]:
        for h in H[:2]:
            full=groups.get(('TimeFilter',h),{})
            for s,a in groups.get((n,h),{}).items():
                if s in full:
                    delta=a-full[s]
                    paired.append(dict(model=n,h=h,seed=s,mse_minus_full=delta[0],mae_minus_full=delta[1]))
    common=set.intersection(*(set(groups.get(('TimeFilter',h),{})) for h in H))
    for s in sorted(common):
        groups['TimeFilter','Avg'][s]=np.mean([groups['TimeFilter',h][s] for h in H],axis=0)
    for name,rows in [('runs',records),('summary',summarize(groups)),('paired',paired),('ot_daily',detail),('channel',channel)]:
        table(name,rows)
    bars(groups)
    if curves:
        fig,ax=plt.subplots(figsize=(11,4))
        ax.plot(range(-96,96),x[11424:11616,-1],color='#283641',lw=2,label='Observed')
        for n,c in curves.items():
            if n in ('TimeFilter','DLinear'):ax.plot(range(96),c,color=COL[NAMES.index(n)],label=n)
        ax.axvline(-.5,color='#AC603B',ls='--')
        ax.set(xlabel='Hours relative to forecast start',ylabel='OT (original units)',title=f'First test window   |   {dates[11520]}   |   seed 2021')
        ax.legend(ncol=3,frameon=False)
        save(fig,'02_ot')
        fig,ax=plt.subplots(figsize=(9,4))
        for n,y in errs.items():
            vals=np.sort(y.ravel())
            ax.plot(vals[::100],np.arange(1,len(vals)+1,100)/len(vals),label=LABEL[NAMES.index(n)],color=COL[NAMES.index(n)])
        ax.axvline(0,color='gray',ls='--')
        ax.set(xlabel='Predicted minus observed OT (original units)',ylabel='Cumulative fraction',title='OT signed errors   |   96 h, all test windows, seed 2021')
        ax.legend(frameon=False);save(fig,'03_errors')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,h in zip(axes,H):
        for i,n in enumerate(NAMES):
            a=[r['ot_mae'] for r in detail if r['model']==n and r['h']==h]
            if a:
                y=np.reshape(a,(-1,h//24)).mean(0)
                ax.plot(np.arange(1,len(y)+1),y,'o-',label=LABEL[i],color=COL[i])
        ax.set(xlabel='Forecast day',ylabel='OT MAE (original units)',title=f'{h} h   |   all windows, seed mean',xticks=range(1,h//24+1))
        if ax.lines:ax.legend(frameon=False,fontsize=8)
    save(fig,'04_horizon')
    hs=[h for h in H if ('TimeFilter',h) in groups]
    if hs:
        fig,ax=plt.subplots(figsize=(7,4))
        a=np.array([[np.mean([r['mae'] for r in channel if r['model']=='TimeFilter' and r['h']==h and r['channel']==ch]) for h in hs] for ch in CHANNELS])
        heat(ax,a,[f'{h} h' for h in hs],CHANNELS,'TimeFilter   |   standardized MAE, seed mean')
        save(fig,'05_variables')
    print('Verified',len(records),'runs. Complete four-horizon seeds:',common)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--require-all',action='store_true')
    main(p.parse_args().require_all)
