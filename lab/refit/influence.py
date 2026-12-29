"""Use the same all-method and fixed-field rank sensitivity checks."""
from crossgate.influence import records,study
FIELD=('refit','motion','policy','old','oldmotion','oldpolicy','dreamer',
       'mpc','reliable','jointactor','ppoactor','bpttactor')

def measure(bench,seeds,order,main,include_controls):
    ids=[int(k) for k,t in order]
    assert len(set(ids))==len(ids) and len(set(FIELD))==12
    result={'full':study(bench,FIELD,seeds,ids,main)}
    if include_controls:result['all']=study(bench,sorted(bench),seeds,ids,main)
    return result
