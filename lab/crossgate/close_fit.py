"""Audit both training arms before the held-out forecast experiment."""
import csv,json
import torch
from .seal import DIR,verify,commit
from .observer import CourseReadout
from .layouts import check,SEEDS
from .forecast import METHODS
from bounded.configure import imports
from bounded.lock import verify as prior
from branches.select import TRIALS,OPTIONS
from bounded.ranking import choose

def csv_rows(p):
    with p.open() as stream:return list(csv.DictReader(stream))

def validate():
    check()
    record=verify('readout')
    assert record['steps']==3600 and record['seeds']==list(SEEDS)
    trained=DIR/'trained'
    n=0
    files=[]
    for seed in SEEDS:
        p=trained/f'prefix-{seed}.csv'
        files.append(p)
        header,=csv_rows(p)
        assert tuple(int(header[q]) for q in ('seed','train','valid'))==(seed,261985,29884)
        assert float(header['seconds'])>0.
        refs=[]
        for key in record['modes']:
            parent=trained/f'{key}-{seed}'
            log=parent/'curve.csv'
            report=parent/'validation.csv'
            net=parent/'weights.pt'
            files.extend((log,report,net))
            curve=csv_rows(log)
            assert [int(r['step']) for r in curve]==list(range(300,3601,300))
            assert all(0.<float(r[k])<100. for r in curve for k in ('loss','validation'))
            model=CourseReadout()
            model.load_state_dict(torch.load(net,map_location='cpu',weights_only=True))
            assert sum(q.numel() for q in model.parameters())==89682
            assert all(q.isfinite().all() for q in model.parameters())
            table=csv_rows(report)
            origin=[r for r in table if r['setting']=='original']
            refs.append(origin)
            assert len(origin)==42
            assert {r['setting'] for r in table}==({'original','isolated'} if key=='isolated' else {'original','shared','masked'})
            n+=1
        assert refs[0]==refs[1]
    assert n==10
    print(n,'readout fits verified')
    return files

def lock():
    fitted=validate()
    doc=prior('m_select')
    assert choose('branches/selection.csv',OPTIONS,TRIALS)==json.loads((DIR.parent/'branches/choices.json').read_text())
    hashes=verify('readout')
    files=['branches/choices.json','branches/selection.csv','bounded/m_select.json',*doc['sha256'],
           DIR/'readout.json',*hashes['sha256'],*fitted]
    files.extend(imports(['crossgate/close_fit.py','crossgate/forecast.py','crossgate/forecast_stats.py']))
    assert not (DIR/'forecast').exists()
    commit('diagnostic',files,methods=METHODS)

if __name__=='__main__':
    torch.set_num_threads(1)
    lock()
