"""Reconstruct distillation choices and count the additional simulation budget."""
from pathlib import Path
import csv,json
from variants import RANKED, STUDENTS
from course import SEEDS

def training():
    import numpy as np
    out={}
    for name,teacher in zip(STUDENTS,('refined',*RANKED.values()),strict=True):
        runs=[]
        for seed in SEEDS:
            d=Path('distilled')/f'{name}-{seed}'
            rows=list(csv.DictReader((d/'train.csv').open()))
            chosen=json.loads((d/'complete.json').read_text())
            assert len(rows)==12 and chosen['teacher']==teacher and not chosen['smoke']
            assert chosen['name']==name and chosen['seed']==seed
            assert chosen['parameters']==109903 and chosen['updates']==12*288
            assert np.isfinite([float(x['loss']) for x in rows]).all()
            history=0
            for j,r in enumerate(rows):
                history+=int(r['decisions'])
                assert int(r['round'])==j+1 and history==int(r['total'])
                assert float(r['fraction'])==min(1.,j/4)
                assert int(r['base'])==1700000000+(seed-62)*26000000+j*2000000
                assert int(r['updates'])==(j+1)*288 and 0<int(r['decisions'])<=128*200
            choices=[r for r in rows if r['finished']]
            assert len(choices)==6
            best=max(choices,key=lambda r:(int(r['primary_gates']),int(r['primary_finished']),
                                            int(r['gates']),int(r['finished']),-float(r['seconds'])))
            assert all(abs(float(best[k])-v)<1.e-8 for k,v in chosen['selected'].items())
            assert (d/'actor.pt').is_file()
            runs.append(dict(round=int(best['round']),decisions=history,
                     elapsed=chosen['elapsed'],starts=12*128,updates=12*288))
        out[name]=dict(teacher=teacher,rounds=[r['round'] for r in runs],
                       **{k:sum(r[k] for r in runs) for k in ('decisions','elapsed','starts','updates')})
    return out

def compare(bench,paired):
    source=dict(zip(STUDENTS,('flight','ppo','motion'),strict=True))
    primary={k:bench[k][(2.,16)] for k in (*STUDENTS,*source.values(),'dreamer','refined')}
    before={k:paired.compare(primary[k],primary[v]) for k,v in source.items()}
    joint={k:paired.compare(primary['imitate'],v) for k,v in primary.items() if k!='imitate'}
    return dict(before=before,joint=joint,training=training())

if __name__=='__main__':print(json.dumps(training(),indent=1))
