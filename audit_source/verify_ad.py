"""Run with Python + numpy, next to the A archive and TimeFilter-Local."""
import csv,io,json,re,zipfile,hashlib
from pathlib import Path
import numpy as np
import os
base=Path(os.environ['TF_INPUT'])
O=Path(os.environ['TF_OUTPUT'])
O.mkdir(parents=True,exist_ok=True)
D=base/'TimeFilter-Local'
z=zipfile.ZipFile(next(base.glob('TimeFilter_全套_A*1222*.zip')))
assert z.testzip() is None
files={n.split('/',1)[1]:n for n in z.namelist() if '/' in n}
def raw(s):
    hits=[f for k,f in files.items() if k.endswith(s)]
    assert len(hits)==1,s
    return z.read(hits[0])
def text(s):return raw(s).decode('utf-8-sig').replace('\r','')
def arr(s):return np.load(io.BytesIO(raw(s)),allow_pickle=False)
def save(n,rows):
    with (O/n).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def readcsv(s):return list(csv.DictReader(text(s).splitlines()))
def scores(r):return np.array([float(r[k]) for k in ('mse','mae')])
def check(a,b):
    d=float(np.max(abs(np.asarray(a)-np.asarray(b))))
    if not d<=1e-4:raise ValueError((a,b,d))
    return d
def calc(p,y):
    e=p.astype(float)-y
    return np.array([(e**2).mean(),abs(e).mean()])
def target(t):
    return np.lib.stride_tricks.sliding_window_view(data[11520:14400],t,axis=0).swapaxes(1,2)
src=D/'data/ETTh1.csv'
x=np.loadtxt(src,delimiter=',',skiprows=1,usecols=range(1,8))
data=((x-x[:8640].mean(0))/x[:8640].std(0)).astype('float32')
names={'Main_TF':'TimeFilter','Abl_woFilter':'no_filter','Abl_woMoELoss':'no_loss','Base_DLinear':'DLinear','Abl_StaticRoute':'Top1'}
logs={}
for n in files:
    if n.endswith('.log'):
        s=text(n)
        m=re.findall(r'>>>>>>>testing : (\S+?)<+',s)
        if m:logs[m[-1]]=s
A={};audit=[];pairs=[];routing=[];stats=[];extra=[]
for r in readcsv('all_runs_raw.csv'):
    l,t,seed=[int(r[k]) for k in ('seq_len','pred_len','seed')]
    method=r['des']; name=names.get(method,method)
    key=(name,t,seed)
    tag=f'L{l}_T{t}_{method}_s{seed}'
    m=json.loads(text(tag+'_run_meta.json')); a=m['args']; v=scores(r)
    assert m['pred_shape']==[2881-t,t,7] and not m['smoke_test']
    assert [m[k] for k in ['seq_len','pred_len','seed','des']]==[l,t,seed,method]
    log=logs[m['setting']]
    err=max(check(v,scores(m['metrics'])),check(v,np.array(re.findall(r'mse:([.0-9e+-]+), mae:([.0-9e+-]+)',log)[-1],float)))
    assert len(m['train_stats']['epoch_logs'])==int(r['epochs_ran'])
    evidence='log+meta'
    if l==96:
        err=max(err,check(v,arr(tag+'_metrics.npy')[[1,0]]))
        evidence+='+metrics'
    if key==('TimeFilter',96,2021):
        y=arr('/true.npy');p=arr('/pred.npy')
        assert p.shape==y.shape==target(t).shape
        check(y,target(t));print('A sample',calc(p,y),'target max diff',check(y,target(t)))
        err=max(err,check(v,calc(p,y)),check(np.sqrt(calc(p,y)[0]),float(r["rmse"])));evidence+='+pred/true'
    assert key not in A
    A[key]=(v,m)
    audit.append(dict(source='A',method=name,L=l,T=t,seed=seed,mse=v[0],mae=v[1],verified=evidence,max_diff=err))
    if method.startswith('Lookback') or (t==96 and seed==2021 and name in ['TimeFilter','DLinear']):
        extra.append(dict(model=m['model'],L=l,T=t,seed=seed,patch=a['patch_len'] if m['model']=='TimeFilter' else '',mse=v[0],mae=v[1]))
assert len(A)==58
for path in sorted(D.glob('runs/*/*/*/run.json')):
    d=json.loads(path.read_text());n,t,s=d['model'],d['h'],d['seed']
    assert d['data_sha256']==hashlib.sha256(src.read_bytes()).hexdigest()
    y,p=[np.load(path.with_name(k+'.npy'),mmap_mode='r') for k in ('true','pred')]
    assert y.shape==p.shape==target(t).shape
    check(y,target(t));v=calc(p,y);err=check(v,scores(d))
    audit.append(dict(source='D',method=n,L=96,T=t,seed=s,mse=v[0],mae=v[1],verified='meta+pred/true',max_diff=err))
    av,m=A[n,t,s]
    if n!='DLinear':
        assert all(m['args'][k]==v0 for k,v0 in d['config'].items() if k!='task_name')
    pairs.append(dict(method=n,T=t,seed=s,A_mse=av[0],D_mse=v[0],A_mae=av[1],D_mae=v[1],D_minus_A_mse=v[0]-av[0],D_minus_A_mae=v[1]-av[1],A_train_s=m['train_stats']['train_wall_time_s'],D_total_s=d['seconds'],A_peak_MiB=m['train_stats']['peak_vram_mb'],D_peak_MiB=d['peak_mib'],protocol='different schedules' if n=='DLinear' else 'matched core config'))
assert len(pairs)==30
for r in readcsv('summary_results.csv'):
    n=names[r['des']];h=r['horizon']
    ts=[96,192,336,720] if h=='Avg' else [int(h)]
    seeds=[2021] if n=='Top1' else [2021,2022,2023]
    a=np.array([np.mean([A[n,t,s][0] for t in ts],0) for s in seeds])
    mean=a.mean(0);sd=a.std(0,ddof=1) if len(a)>1 else [None,None]
    check(mean,[float(r[k+'_mean']) for k in ['mse','mae']])
    if len(a)>1:check(sd,[float(r[k+'_std']) for k in ['mse','mae']])
    stats.append(dict(model=n,T=h,n=len(a),mse=mean[0],mse_sd=sd[0],mae=mean[1],mae_sd=sd[1],paper_mse=r['paper_mse'],paper_mae=r['paper_mae']))
dr=list(csv.DictReader((D/'outputs/routing.csv').open(encoding='utf-8-sig')))
for f in sorted(files):
    if '/routing_stats_all/L96_T96_' not in f:continue
    method,seed=re.search(r'T96_(.*)_s(\d+)_routing',f).groups()
    n=names[method]; u=arr(f); g=u['routing_gate_mean']
    assert int(u['routing_samples'][0])==2785
    for j,v in enumerate(g.mean((1,2)),1):
        rr=[r for r in dr if r['seed']==seed and r['model']==n and int(r['layer'])==j]
        d=[np.mean([float(r['rate']) for r in rr if r['expert']==k]) for k in ['Spatial','Temporal','Joint']] if rr else ['']*3
        routing.append(dict(model=n,seed=seed,layer=j,A_space=v[0],A_time=v[1],A_joint=v[2],D_space=d[0],D_time=d[1],D_joint=d[2]))
        if n=='TimeFilter':check(v,d)
save('audit.csv',audit);save('matched.csv',pairs);save('routing_check.csv',routing)
save('primary.csv',stats);save('lookback_2021.csv',sorted(extra,key=lambda r:(r['model'],r['L'])))
print('max error',max(r['max_diff'] for r in audit))
for n in names.values():
    a=[r for r in pairs if r['method']==n]
    if a:print(n,np.max(np.abs([[r['D_minus_A_mse'],r['D_minus_A_mae']] for r in a]),0))
print('ok',len(audit),len(pairs),len(stats))
rows=[]
for n in ['TimeFilter','no_filter','no_loss','DLinear']:
    for h in [96,192,336,720,'Avg']:
        ts=[96,192,336,720] if h=='Avg' else [h]
        a=[r for r in pairs if r['method']==n and r['T'] in ts]
        if len(a)!=3*len(ts):continue
        rec=dict(model=n,h=h)
        for who in ['A','D']:
            for k in ['mse','mae']:
                vals=[np.mean([r[who+'_'+k] for r in a if r['seed']==s]) for s in [2021,2022,2023]]
                rec[who+'_'+k]=np.mean(vals)
                rec[who+'_'+k+'_sd']=np.std(vals,ddof=1)
        rows.append(rec)
save('paired_summary.csv',rows)
def fmt(v):return f'{v:.4f}'
lines=['# ETTh1 · 多种子实验主表','','选用 A 的统一流程，C、D 单列复核。主表不按测试误差逐格择优。B 的单种子扩展另列。','',
       '|方法|预测长度|MSE（均值 ± 样本标准差）|MAE（均值 ± 样本标准差）|论文 MSE / MAE|',
       '|---|---:|---:|---:|---:|']
for r in stats:
    if r['model']=='Top1':continue
    lines.append(f"|{r['model']}|{r['T']}|{r['mse']:.4f} ± {r['mse_sd']:.4f}|{r['mae']:.4f} ± {r['mae_sd']:.4f}|{r['paper_mse']} / {r['paper_mae']}|")
lines.extend(['','L=96。三个种子为 2021、2022、2023。Avg 先在同一种子内平均四个步长，再跨种子计算均值与样本标准差。论文参考列取自 A 的对照表，TimeFilter 与 DLinear 见表 8，消融见表 11。','',
              'no_filter 跳过图构建后的分片过滤，同时不再计算门控损失。no_loss 保留过滤、去掉辅助损失。DLinear 为 A 的对照配置。固定选一个专家的 Top1 仅跑了一个种子，见 primary.csv，不纳入上表。','',
              '## 回看长度与分片长度联合变化','','固定预测 96 小时，统一取种子 2021。每格为 MSE / MAE。','',
              '|历史长度|分片长度|TimeFilter|DLinear|','|---:|---:|---:|---:|'])
for l in (48,96,192,336,512):
    u,v=sorted([r for r in extra if r['L']==l],key=lambda r:r['model'],reverse=True)
    lines.append(f"|{l}|{u['patch']}|{u['mse']:.4f} / {u['mae']:.4f}|{v['mse']:.4f} / {v['mae']:.4f}|")
lines.append('\n各设置同时改变回看窗口、分片长度，且只有一次运行。仅作探索，不据此选取主实验超参。')
(O/'SUMMARY_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')

