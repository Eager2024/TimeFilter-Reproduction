"""Test-only instrumentation of the official mask_moe. No model edits required."""
import sys, json, types
from pathlib import Path
import numpy as np
import torch
from analyze import OUT, CHANNELS, heat, save, table, plt
sys.path.insert(0,str(Path.cwd()))
if Path('models/TimeFilter.py').exists():
    from models.TimeFilter import Model
else:
    from TimeFilter import Model
from layers.TimeFilter_layers import mask_moe

@torch.no_grad()
def extract(folder):
    meta=json.loads((folder/'run.json').read_text())
    net=Model(types.SimpleNamespace(**meta['config'])).cuda().eval()
    net.load_state_dict(torch.load(folder/'checkpoint.pth',map_location='cuda',weights_only=True))
    x=np.load(folder/'input.npy')
    ref=np.load(folder/'pred.npy')
    i=torch.arange(336,device='cuda')
    s,t=i[:,None]%48==i%48,i[:,None]//48==i//48
    masks=torch.stack([s&~t,t&~s,~s&~t],1).float()
    stats=[]
    confidence=[]
    def capture(layer):
        original=layer.noisy_top_k_gating
        counts=torch.zeros(7,3,device='cuda',dtype=torch.int64)
        stats.append(counts)
        probs=torch.zeros(7,3,device='cuda',dtype=torch.float64)
        confidence.append(probs)
        def wrapped(a,training):
            assert not training
            gate,loss=original(a,training)
            # Independent check: the expert crossing cumulative mass > p is retained.
            prob=layer.gate(a).softmax(-1)
            ordered,idx=prob.sort(descending=True)
            keep=torch.cat((torch.ones_like(ordered[...,:1],dtype=torch.bool),
                            ordered.cumsum(-1)[...,:-1]<=layer.top_p),-1)
            assert torch.equal(torch.zeros_like(keep).scatter(-1,idx,keep),gate.bool())
            probs.add_(prob.reshape(-1,7,48,3).sum((0,2),dtype=torch.float64))
            counts.add_(gate.reshape(-1,7,48,3).sum((0,2),dtype=torch.int64))
            return gate,loss
        layer.noisy_top_k_gating=wrapped
    for layer in net.modules():
        if isinstance(layer,mask_moe):capture(layer)
    assert len(stats)==2
    maxdiff=0.
    for offset in range(0,len(x),32):
        pred=net(torch.from_numpy(x[offset:offset+32]).cuda(),masks,False)[0].cpu().numpy()
        maxdiff=max(maxdiff,float(abs(pred-ref[offset:offset+32]).max()))
    if maxdiff>1e-4:raise ValueError(f'Prediction mismatch {maxdiff}')
    total=len(x)*meta['config']['n_heads']*48
    counts=torch.stack(stats).cpu().numpy()
    assert (counts.sum(-1)>=total).all() and (counts<=total).all()
    print(folder,'max prediction change',maxdiff)
    return counts,total,maxdiff,torch.stack(confidence).cpu().numpy()/total

def main():
    rows=[];a={'TimeFilter':[],'no_loss':[]}
    seeds={k:[] for k in a}
    for path in sorted(Path('runs').glob('*/96/*/run.json')):
        name=path.parts[1]
        if name not in a:continue
        folder=path.parent
        counts,total,diff,prob=extract(folder)
        seeds[name].append(folder.name)
        a[name].append(counts/total)
        for layer,group in enumerate(counts,1):
            for i,(ch,values) in enumerate(zip(CHANNELS,group)):
                for k,(label,v) in enumerate(zip(['Spatial','Temporal','Joint'],values)):
                    rows.append(dict(model=name,seed=folder.name,layer=layer,channel=ch,expert=label,count=v,total=total,rate=v/total,confidence=prob[layer-1,i,k],max_pred_diff=diff))
    if not rows:raise SystemExit('Missing 96h results')
    table('routing',rows)
    names=[n for n in a if a[n]]
    fig,axes=plt.subplots(len(names),2,figsize=(10,4*len(names)+.6),squeeze=False)
    for i,n in enumerate(names):
        for j,ax in enumerate(axes[i]):
            title=('TimeFilter' if n=='TimeFilter' else 'w/o MoE loss')+f'   /   Layer {j+1}  (n={len(a[n])})'
            heat(ax,np.mean(a[n],0)[j],['Spatial','Temporal','Joint'],CHANNELS,title,fmt='.1%',vmax=1)
    fig.suptitle('Filter selection   |   96 h, multiple selections allowed')
    save(fig,'06_routing')
    fig,axes=plt.subplots(1,len(names),figsize=(11,5),squeeze=False)
    for ax,n in zip(axes[0],names):
        vals=np.mean(a[n],axis=2).reshape(-1,3)
        labels=[f'{s}  /  L{j}' for s in seeds[n] for j in [1,2]]
        heat(ax,vals,['Spatial','Temporal','Joint'],labels,
             'TimeFilter' if n=='TimeFilter' else 'w/o MoE loss',fmt='.1%',vmax=1)
    fig.suptitle('Test selection rates by seed and layer   |   96 h, all channels')
    save(fig,'07_seed_routing')

if __name__=='__main__':main()
