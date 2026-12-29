"""Condition extra progress on predicted room. No controller sees a true radius."""
from dataclasses import replace
import numpy as np

def permit(tape):
    # Triangle bound at the two predicted crossings. These are nominal
    # errors and marginal error forecasts, not a joint confidence set.
    norm=np.linalg.norm(tape.err.numpy(),axis=2)
    q=tape.spread.numpy()
    load=np.where(tape.t.numpy()>0,norm+q,0.).max(1)
    return np.clip((.30-load)/.15,0.,1.)

def reference(cfg,plan,tape,rule):
    size=rule.factor
    if rule.guard:size=size*permit(tape)
    elif size==1.:return plan
    return replace(plan,speed=cfg.speed+size*(plan.speed-cfg.speed),
                        boost=cfg.boost+size*(plan.boost-cfg.boost))
