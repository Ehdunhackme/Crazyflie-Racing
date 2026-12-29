"""Fit the speed correction on the simulated joint pilot's logged decisions."""
from pathlib import Path
from typing import NamedTuple
import argparse,csv,json,math,hashlib
import torch
from torch import nn
from torch.nn import functional as F

class Pair(NamedTuple):
    obs:torch.Tensor
    plus:torch.Tensor
    time:torch.Tensor
    lane:torch.Tensor
    target:torch.Tensor
    move:torch.Tensor

D=15+3+3+3+3+9+2*21+2

class Advantage(nn.Module):
    def __init__(self):
        super().__init__()
        self.core=nn.Sequential(nn.Linear(D,96),nn.SiLU(),nn.Linear(96,64),
                                nn.SiLU(),nn.Linear(64,2))
        nn.init.zeros_(self.core[-1].weight)
        nn.init.zeros_(self.core[-1].bias)
    def forward(self,z):
        # Values are in units of 50 ms.
        return self.core(z)*.05

STEPS=1600

BATCH=256

def huber(x,y):
    return F.huber_loss(x,y,delta=.15)/(.05**2)

def chosen(output,index):
    return output.gather(1,index[:,None]).squeeze(1)

@torch.no_grad()
def diagnostics(net,train,valid):
    y=valid.target[:,0]
    z=chosen(net(valid.obs),valid.plus)
    means=torch.stack([train.target[train.plus==k,0].mean() for k in (0,1)])
    keep=y.abs()>.005
    def scores(proposal):
        return dict(absoluteMs=float(1.e3*(proposal-y).abs().mean()),loss=float(huber(proposal,y)),
                    correct=int((proposal[keep]*y[keep]>0).sum()))
    return dict(count=len(y),nontrivial=int(keep.sum()),meanBySignMs=(1000*means).tolist(),
                zero=scores(torch.zeros_like(y)),constant=scores(means[valid.plus]),learned=scores(z))

def train(seed,path,learn,stop):
    torch.manual_seed(534765+seed)
    value=Advantage()
    checkpoint=path/'selected.pt'
    assert not checkpoint.exists()
    best=float('inf')
    opt=torch.optim.AdamW(value.parameters(),lr=.0015,weight_decay=.025)
    with (path/'loss.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['step','train','validation'])
        for j in range(1,STEPS+1):
            opt.param_groups[0]['lr']=.0015*min(1.,j/80.)*(.12+.88*math.cos(math.pi*j*.5/STEPS)**2)
            i=torch.randint(len(learn.obs),(BATCH,))
            z=chosen(value(learn.obs[i]),learn.plus[i])
            cost=huber(z,learn.target[i,0])
            opt.zero_grad(set_to_none=True)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(value.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if j%100:continue
            info=diagnostics(value,learn,stop)
            v=info['learned']['loss']
            w.writerow([j,float(cost.detach()),v])
            if v<best:
                best=v
                index=j
                torch.save(value.state_dict(),checkpoint)
    value.load_state_dict(torch.load(checkpoint,weights_only=True,map_location='cpu'))
    stats=diagnostics(value,learn,stop)
    assert stats['learned']['loss']==best
    stats.update(selected=index,train=len(learn.obs),params=sum(p.numel() for p in value.parameters()))
    return stats


def get(path):
    return torch.load(path,map_location='cpu',weights_only=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("fit"),help="new directory to create")
    p.add_argument("--strict",action="store_true",help="also require bitwise identical weights")
    args=p.parse_args()
    root=Path(__file__).resolve().parent
    for line in (root/"SHA256SUMS").read_text(encoding="utf8").splitlines():
        key,relative=line.split("  ",1)
        data=root/relative
        if data.resolve().parent!=root or data.is_symlink():
            raise ValueError("Use files from the unmodified archive.")
        if hashlib.sha256(data.read_bytes()).hexdigest()!=key:
            raise ValueError("Changed input "+relative)
    if args.out.exists() or args.out.is_symlink():
        p.error("Pick a new --out folder")
    torch.set_num_threads(1)
    ref=json.loads((root/"record.json").read_text(encoding="utf8"))
    examples,stop=[Pair(**get(root/(f+".pt"))) for f in ("train","stop")]
    print(f"Fitting {len(examples.obs):,} decisions, selecting on {len(stop.obs):,}.")
    assert len(examples.obs)==ref["train"] and len(stop.obs)==ref["count"]
    args.out.mkdir()
    stats=train(ref["seed"],args.out,examples,stop)
    a=get(args.out/"selected.pt")
    b=get(root/"reference.pt")
    assert set(a)==set(b)
    assert all(torch.isfinite(t).all() for t in a.values())
    exact=all(torch.equal(a[k],b[k]) for k in a)
    print(f"Selected update {stats['selected']:,} of {STEPS:,}. Recorded {ref['selected']:,}.")
    print("Early stopping set          MAE (ms)   Signs right on changes over 5 ms")
    for key,tag in (("zero","Predict zero"),("constant","Average for that sign"),("learned","Neural network")):
        m=stats[key]
        print(f"{tag:<25} {m['absoluteMs']:>8.2f}    {m['correct']:,} / {stats['nontrivial']:,}")
    print("Every trained tensor equals the recorded one:",exact)
    stats["sameTensors"]=exact
    stats["torch"]=str(torch.__version__)
    (args.out/"report.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+chr(10),encoding="utf8")
    if args.strict and not exact:raise SystemExit("Training completed but the weights differ.")

if __name__=="__main__":main()
