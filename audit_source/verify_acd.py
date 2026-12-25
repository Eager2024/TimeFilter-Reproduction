from verify_ad import *
c=zipfile.ZipFile(next(base.glob('TimeFilter_全套_C*5060.zip')))
assert c.testzip() is None
def get(s):
    a=[c.read(n) for n in c.namelist() if n.endswith('/'+s)]
    assert a and len(set(a))==1,s
    b=a[0]
    return b.decode('utf16' if b.startswith(b'\xff\xfe') else 'utf-8-sig').replace('\r','')
def table(s):
    return list(csv.DictReader(get(s).splitlines()))
meta=json.loads(get('run_meta.json'))
assert hashlib.sha256(src.read_bytes().replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')).hexdigest()==meta['dataset']['sha256'].lower()
mapping={'w/o Filter':'no_filter','TimeFilter':'TimeFilter','DLinear':'DLinear'}
C={}
for r in meta['runs']:
    if not r['formal']:continue
    n,t,s=mapping[r['setting']],r['pred_len'],r['seed']
    log=get('01_full_code/'+r['log_file'])
    assert f'test {2881-t}' in log and f'_sl96_ll48_pl{t}_' in log
    assert re.search(r'Learning Rate:\s*0.0001',log) and re.search(r'Lradj:\s*cosine',log)
    assert log.count('cost time:')==10
    if s!=2021:assert re.search(r'Fix Seed:\s*'+str(s),log)
    v=np.array(re.findall(r'mse:([\d.e+-]+), mae:([\d.e+-]+)',log)[-1],float)
    row,=[x for x in table('seed_results.csv') if (x['setting'],int(x['pred_len']),int(x['seed']))==(r['setting'],t,s)]
    err=max(check(v,scores(row)),check(v,[r['test_mse'],r['test_mae']]))
    assert (n,t,s) not in C
    C[n,t,s]=v
    audit.append(dict(source='C',method=n,L=96,T=t,seed=s,mse=v[0],mae=v[1],verified='log+meta+csv',max_diff=err))
assert len(C)==18
out=[]
for r in table('etth1_three_seed_summary.csv'):
    n,t=mapping[r['setting']],int(r['pred_len'])
    v=np.array([C[n,t,s] for s in (2021,2022,2023)])
    check(np.r_[v.mean(0),v.std(0,ddof=1)],[float(r[k]) for k in ['mse_mean','mae_mean','mse_sd','mae_sd']])
    rec=dict(method=n,T=t)
    for who in 'ACD':
        a0=np.array([scores(x) for x in audit if (x['source'],x['method'],x['T'],x['L'])==(who,n,t,96)])
        assert len(a0)==3
        for k,col in zip(['mse','mae'],a0.T):
            rec[who+'_'+k]=col.mean()
            rec[who+'_'+k+'_sd']=col.std(ddof=1)
    rec['protocol']='separate schedules' if n=='DLinear' else 'matched core config'
    out.append(rec)
    print(n,t,*[f"{rec[w+'_mse']:.6f}/{rec[w+'_mae']:.6f}" for w in 'ACD'])
assert len(out)==6
save('audit.csv',audit);save('comparison.csv',out)
print(len(audit),max(x['max_diff'] for x in audit))
with (O/'SUMMARY_RESULTS.md').open('a',encoding='utf8') as f:
    f.write('\n\n## 三人共同覆盖的设置\n\n每格为三个种子的平均 MSE / MAE。DLinear 的训练配置各异，分开解读。C 仅有日志和指标记录，无法从预测数组重算。\n\n|方法|预测长度|A|C|D|\n|---|---:|---:|---:|---:|\n')
    for r in out:
        f.write(f"|{r['method']}|{r['T']}|"+'|'.join(f"{r[w+'_mse']:.5f} / {r[w+'_mae']:.5f}" for w in 'ACD')+'|\n')
