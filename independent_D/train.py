"""Independent ETTh1 runner. Call from project root. Resume completed runs."""
import argparse, datetime, hashlib, json, math, random, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from TimeFilter import Model
from layers.TimeFilter_layers import mask_moe

DATA = Path("data/ETTh1.csv")
SHA = hashlib.sha256(DATA.read_bytes()).hexdigest()
assert SHA == "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"
x = np.loadtxt(DATA, delimiter=",", skiprows=1, usecols=range(1,8))
z = torch.tensor((x-x[:8640].mean(0))/x[:8640].std(0), dtype=torch.float32, device="cuda")
i = torch.arange(336,device="cuda")
S,T = i[:,None]%48==i%48, i[:,None]//48==i//48
masks = torch.stack([S&~T,T&~S,~S&~T],1).float()

class DLinear(nn.Module):
    """Shared trend + remainder linear heads. Moving average with endpoint padding."""
    def __init__(self,h):
        super().__init__()
        self.trend, self.rest = nn.Linear(96,h), nn.Linear(96,h)
    def forward(self,x,*args):
        a = x.transpose(1,2)
        b = nn.functional.avg_pool1d(nn.functional.pad(a,(12,12),mode="replicate"),25,1)
        return (self.trend(b)+self.rest(a-b)).transpose(1,2), 0.

def run(name,h,seed):
    folder=Path("runs")/name/str(h)/str(seed)
    done=folder/"run.json"
    if done.exists(): return
    folder.mkdir(parents=True,exist_ok=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    cfg=SimpleNamespace(task_name="long_term_forecast",seq_len=96,pred_len=h,c_out=7,enc_in=7,d_model=128,d_ff=128 if h==720 else 256,patch_len=2,alpha=.1,top_p=.5,pos=0,n_heads=4,e_layers=2,dropout=.8)
    net=(DLinear(h) if name=="DLinear" else Model(cfg)).cuda()
    if name=="no_filter":
        # Skip PSF after graph construction, including its auxiliary loss.
        for mod in net.modules():
            if isinstance(mod,mask_moe):
                mod.forward=lambda *args: (1.,0.)
    lr=.001 if name=="DLinear" else .0001
    opt=torch.optim.Adam(net.parameters(),lr=lr)
    windows=z.unfold(0,96+h,1).transpose(1,2)
    train=windows[:8640-96-h+1]
    val=windows[8640-96:11520-96-h+1]
    test=windows[11520-96:14400-96-h+1]
    assert len(test)==2881-h==len(val)
    print("start",folder,len(train),len(test),flush=True)
    @torch.no_grad()
    def predict(data):
        net.eval()
        return torch.cat([net(b[:,:96],masks,False)[0] for b in data.split(32)])
    log=[]
    for epoch in range(10):
        net.train()
        opt.param_groups[0]["lr"]=lr*(1+math.cos(epoch*math.pi/10))/2
        torch.cuda.synchronize()
        t=time.perf_counter()
        total=0.
        for ids in torch.randperm(len(train)).split(32):
            b=train[ids.cuda()]
            opt.zero_grad()
            p,aux=net(b[:,:96],masks,True)
            loss=(p-b[:,96:]).square().mean()
            if name=="TimeFilter": loss=loss+.05*aux
            loss.backward()
            opt.step()
            total+=loss.detach()*len(ids)
        train_loss=total.item()/len(train)
        seconds=time.perf_counter()-t
        vmse=(predict(val)-val[:,96:]).square().mean().item()
        if not math.isfinite(vmse+train_loss): raise ValueError(folder)
        log.append(dict(epoch=epoch+1,loss=train_loss,val_mse=vmse,train_s=seconds,lr=opt.param_groups[0]["lr"]))
        (folder/"epochs.json").write_text(json.dumps(log,indent=2))
        print(folder,epoch+1,round(vmse,6),round(seconds,2),flush=True)
    torch.save(net.state_dict(),folder/"checkpoint.pth")
    pred=predict(test)
    true=test[:,96:]
    diff=pred-true
    for k,a in [('pred',pred),('true',true),('input',test[:,:96])]:
        np.save(folder/(k+'.npy'),a.cpu().numpy())
    meta=dict(model=name,h=h,seed=seed,n=len(test),mse=diff.square().mean().item(),mae=diff.abs().mean().item(),
              seconds=time.perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,
              ms_step=sum(r['train_s'] for r in log)*100/math.ceil(len(train)/32),
              data_sha256=SHA,gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
              date=datetime.datetime.now().astimezone().isoformat(),config=vars(cfg) if name!='DLinear' else dict(kernel=25))
    print("done",folder,meta["mse"],meta["mae"],flush=True)
    done.with_suffix(".tmp").write_text(json.dumps(meta,indent=2,allow_nan=False))
    done.with_suffix(".tmp").replace(done)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--scope",choices=['all','main','quick'],default='all')
    args=parser.parse_args()
    models=['TimeFilter','DLinear','no_filter','no_loss']
    for seed in (2021,2022,2023):
        for name in models:
            for h in (96,192):
                if args.scope=='quick' and (seed!=2021 or h!=96):continue
                run(name,h,seed)
    if args.scope=='all':
        for seed in (2021,2022,2023):
            for h in (336,720):run('TimeFilter',h,seed)
