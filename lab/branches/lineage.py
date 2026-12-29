"""Load an exact held checkpoint without adapting on the evaluation courses."""
import torch
from pilot import load_world,weights
from .student import Student
from .authority import Limit
from .manifest import ARMS
from .warm import DIR

STARTS={'warm':'imitate','warmmotion':'imitatemotion','warmpolicy':'imitateppo'}
ZERO={'small':'imitate','smallmotion':'imitatemotion','smallpolicy':'imitateppo'}
CONTROL=(*STARTS,*ZERO)
CHECKPOINTS=(4,8,12,16)
SCALES=(100,60)
OPTIONS={arm:tuple(f'{j}x{strength}' for j in CHECKPOINTS for strength in SCALES) for arm in ARMS}

def load_state(p):
    return torch.load(p,map_location='cpu',weights_only=True)

def fetch(arm,seed,name,*,cap=True):
    assert name in OPTIONS.get(arm,('fixed',))
    w=load_world(weights(seed))
    parent=ARMS[arm][0] if arm in ARMS else {**STARTS,**ZERO}[arm]
    net=Student(seed,parent)
    if arm not in ZERO:
        state=load_state(DIR/'warm'/f'{parent}-{seed}'/'residual.pt')
        if arm in ARMS:
            method=ARMS[arm][1]
            j,scale=map(int,name.split('x'))
            latest=load_state(DIR/'trained'/f'{parent}-{method}-{seed}'/f'policy-{j}.pt')
            if scale==100:state=latest
            else:state={k:torch.lerp(value,latest[k],scale*.01) for k,value in state.items()}
        net.residual.load_state_dict(state,strict=True)
    if cap:net.limit=Limit(.45)
    return w,net.requires_grad_(False).eval()
