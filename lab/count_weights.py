"""Count the parameters in every exported seed. No flight or GPU required."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
import torch
from fit import critic
from course import SEEDS
from variants import STUDENTS

def tensors(name):
    data=torch.load(name,map_location='cpu',weights_only=True)
    assert all(torch.isfinite(v).all() for v in data.values()),name
    return data

def total(d):return sum(v.numel() for v in d.values())

def audit(student=True):
    torch.set_num_threads(1)
    record=json.loads(Path('run-record.json').read_text())
    config=record['parameters']
    base=tensors('camera-best.pt')
    assert total(base)==config['baseline']
    v=sum(x.numel() for x in critic().parameters())
    assert v==config['critic_train_only']
    rows=[]
    for s in SEEDS:
        big=total(tensors(f'gate-320-{s+100}.pt'))
        small=total(tensors(f'gate-96-{s+100}.pt'))
        head=total(tensors(f'envelope-{s+100}.pt'))
        assert big==config['observer'] and head==config['confidence_head']
        folders=['flight','ppo','motion','critic','width/flight']
        if student:folders += ['distilled/'+mode for mode in STUDENTS]
        for k in folders:
            file=f'{k}-{s}/actor.pt'
            net=tensors(file)
            assert all(torch.equal(net['base.'+name],p) for name,p in base.items()),file
            assert total(net)-total(base)==config['actor_residual']
        full=total(net)+big
        assert full==config['inference_networks'] and full+head==config['with_error_head']
        for k in ('flight','ppo','motion'):
            a=np.load(f'{k}-{s}/selected.npy',allow_pickle=False)
            assert a.size==config['feedback_settings'] and np.isfinite(a).all()
        # policy_keys includes a decoder in the upstream checkpoint. Its
        # parameters travel with the policy. RacingDreamer.policy never calls
        # the image/state reconstruction head. Report both file and module sizes.
        modules=Counter()
        with np.load(f'dreamer-{s}/policy.npz',allow_pickle=False) as policy:
            for key in policy.files:modules[key.split('/')[0]]+=policy[key].size
        assert set(modules)=={'enc','dyn','pol','dec'}
        exported=sum(modules.values())
        parts=exported-modules['dec']
        trained=next(r['parameters'] for r in record['runs'] if r['method']=='DreamerV3' and r['seed']==s)
        assert small==config['observer96']
        assert exported==config['dreamer_policy_file'] and parts==config['dreamer_encoder_dynamics_policy']
        assert trained==config['dreamer_train'] and exported<trained
        rows.append(dict(observer=big,small=small,base=total(base),actor=total(net)-total(base),
                         critic=v,joint=full,head=head,dreamerTrainLog=trained,
                         dreamerSaved=exported,dreamerModules=dict(modules),dreamerWithoutDecoder=parts))
    assert all(row==rows[0] for row in rows)
    print('All five seeds agree. Frozen base identical for',len(folders)*len(SEEDS),'actors.')
    print(json.dumps(rows[0],sort_keys=True))

if __name__=='__main__':
    import sys
    audit('--before-students' not in sys.argv)
