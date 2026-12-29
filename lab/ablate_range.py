"""Matched retraining on the same data. Withhold longitudinal features.

Use a distinct working directory for all weights and logs. The true x is a
supervision target for both fits. Both models start their correction at the
observed depth. The ablated GRU sees neither change in world x nor the
relative range nor forward ego speed. Its head retains the same scale factor.
"""
from pathlib import Path
import argparse
import world

original=world.inputs
def mask(delta,vel,dt,relative,ego):
    x=original(delta,vel,dt,relative,ego)
    x[...,[0,6,9]]=0.
    return x

if __name__=='__main__':
    assert Path.cwd().name=='without-range', 'Use a separate output directory named without-range'
    world.inputs=mask
    from train_gpu import train
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--steps',type=int,required=True)
    a=p.parse_args()
    train(a.steps,a.seed,'cuda')
