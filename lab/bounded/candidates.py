"""Settings used for the final bounded-feedback coefficient selection."""
from dataclasses import dataclass,replace
from arrival import choice
from .development import METHODS,FAST
from .learn import coefficients,params,components,Controller

@dataclass(frozen=True)
class Profile:
    step:int|str
    speed:float=1.25
    extra:float=.05
    boost:float=0.
    learned:bool=False

SCHEME={f'fit{j}':Profile(j) for j in (0,8,16,24,32)}
SCHEME.update(previous=Profile('selected'),push=Profile(0,boost=.08),
              neural=Profile(32,learned=True))
OPTIONS={method:tuple(SCHEME) for method in METHODS}

def make(method,seed,name,*,bounded=True):
    assert method in METHODS and name in SCHEME
    w,a,_=components(method,seed)
    return given(method,seed,name,w,a,bounded=bounded)

def given(method,seed,name,w,a,*,bounded=True):
    r=SCHEME[name]
    cfg=replace(FAST,bounded=bounded,speed=r.speed,extra=r.extra,boost=r.boost)
    p=params(coefficients(method,seed,r.step))
    opts=choice()
    if r.learned:opts=replace(opts,mix=1.)
    return Controller(w,a,p,cfg,opts=opts)
