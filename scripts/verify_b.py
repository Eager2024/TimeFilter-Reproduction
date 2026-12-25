import json,csv,re,math
from pathlib import Path
root=Path(__file__).resolve().parents[1]
ev=root/'04_实验记录'/'B'
def read(n):return (ev/n).read_text(encoding='utf-8-sig')
m=json.loads(read('run_meta.json'))
ref=json.loads(read('repro_results.json'))
def vals(x):return [x['mse'],x['mae']]
def compare(a,b):
    d=max(abs(x-y) for x,y in zip(a,b))
    if not d<=1e-4: raise ValueError((a,b))
    return d
def get(s):return [list(map(float,v)) for v in re.findall(r'mse:([\d.e+-]+), mae:([\d.e+-]+)',s)]
txt=get(read('result_long_term_forecast.txt'))
rows=[];avg=[]
for r in m['runs']:
    ds=r['dataset'];l,t=r['seq_len'],r['pred_len']
    log=read(r['log_file']).split('Args in experiment:')[r['block_index']]
    v=get(log)
    if r['status']!='completed':
        assert not v and (ds,l,t)==('Weather',720,192)
        continue
    assert len(v)==1 and f'_sl{l}_' in log and f'_pl{t}_' in log
    v=v[0]
    d=max(compare(v,vals(r)),compare(v,vals(ref[ds]['runs'][f'L{l}_T{t}'])),compare(v,min(txt,key=lambda a:sum(abs(x-y) for x,y in zip(a,v)))))
    p=ref[ds]['paper']
    i=p['horizons'].index(t)
    times=re.findall(r'cost time: ([\d.e+-]+)',log)
    rows.append(dict(dataset=ds,L=l,T=t,seed=r['seed'],mse=v[0],mae=v[1],rmse=math.sqrt(v[0]),paper_mse=p['mse'][i] if l==96 else '',paper_mae=p['mae'][i] if l==96 else '',epochs=len(times),epoch_seconds=sum(map(float,times)),max_diff=d))
assert len(rows)==len({(r['dataset'],r['L'],r['T']) for r in rows})==24
for ds in ref:
    rr=[r for r in rows if r['L']==96 and (r['dataset'].startswith('ETT') if ds=='ETT_avg' else r['dataset']==ds)]
    v=[sum(r[k] for r in rr)/len(rr) for k in ['mse','mae']]
    compare(v,vals(ref[ds].get('avg_L96',ref[ds])))
    p=ref[ds]['paper'] if ds=='ETT_avg' else ref[ds]['paper']['avg']
    avg.append(dict(dataset=ds,n=len(rr),mse=v[0],mae=v[1],paper_mse=p[0],paper_mae=p[1],delta_mse=v[0]-p[0],delta_mae=v[1]-p[1]))
    print(ds,v,p)
for name,rr in [('runs',rows),('averages',avg)]:
    with (ev/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
