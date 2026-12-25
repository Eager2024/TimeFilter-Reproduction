"""Offline check against the shipped evidence without training or raw datasets."""
import csv,json,math,re
from pathlib import Path
E=Path(__file__).resolve().parents[1]/'04_实验记录'
def read(p):return p.read_text(encoding='utf-8-sig')
def table(p):return list(csv.DictReader(read(p).splitlines()))
def match(x,y):
 for k in ('mse','mae'):
  if not abs(float(x[k])-float(y[k]))<=1e-4:raise ValueError((x,y))
a=table(E/'audit_130.csv')
assert len(a)==len({tuple(r[k] for k in ['source','dataset','method','L','T','seed']) for r in a})==130
for r in a:
 u,n,l,t,s=[r[k] for k in ['source','method','L','T','seed']]
 assert abs(float(r['rmse'])**2-float(r['mse']))<1e-7
 if u=='D':v=json.loads(read(E/u/'runs'/n/t/s/'run.json'))
 if u=='B':v=json.loads(read(E/u/'repro_results.json'))[r['dataset']]['runs'][f'L{l}_T{t}']
 if u=='C':
  name={'no_filter':'w/o Filter'}.get(n,n)
  v,=[x for x in table(E/u/'seed_results.csv') if (x['setting'],x['pred_len'],x['seed'])==(name,t,s)]
 if u=='A':
  des={'TimeFilter':'Main_TF','no_loss':'Abl_woMoELoss','no_filter':'Abl_woFilter','DLinear':'Base_DLinear','Top1':'Abl_StaticRoute'}.get(n,n)
  v,=[x for x in table(E/u/'parameters.csv') if (x['des'],x['seq_len'],x['pred_len'],x['seed'])==(des,l,t,s)]
 match(r,v)
for u in 'AC':
 logs=[re.findall(r'mse:([\d.e+-]+), mae:([\d.e+-]+)',read(p)) for p in (E/u/'logs').rglob('*.log') if 'smoke' not in p.name and 'seed_verify' not in p.name]
 assert len(logs)==sum(r['source']==u for r in a)
 for x in logs:
  m,h=map(float,x[-1])
  assert any(r['source']==u and abs(float(r['mse'])-m)<1e-6 and abs(float(r['mae'])-h)<1e-6 for r in a)
print('PASS',len(a))
