"""Use the same seed and layout as the median finish, regardless of the intervention's result."""
import json,csv
import numpy as np
from pathlib import Path
from save_cases import Fleet,replay,components

def check(ref,held):
    assert all(ref[key]==held[key] for key in ('speed','seed','policy','start','span'))
    start=ref['start']
    i=20*start+1
    assert ref['images'][:start]==held['images'][:start]
    assert ref['motion'][:i]==held['motion'][:i]
    assert ref['rows'][:start+1]==held['rows'][:start+1]
    assert all(im==[112*84*10] for im in held['images'][start:start+held['span']])
    assert ref['rows'][-1][16]==1
    # Gate trajectories continue at exactly the same wall clock times.
    length=min(len(ref['motion']),len(held['motion']))
    assert np.array_equal(np.array(ref['motion'][:length])[:,17:],np.array(held['motion'][:length])[:,17:])
    assert length>i
    assert not np.array_equal(np.array(ref['motion'][i:length])[:,1:4],np.array(held['motion'][i:length])[:,1:4])
    assert held['rows'][-1][16] in (1,2,3,4)
    print('Same initial trajectory through %.1f s, same gate motion, outcome %d after %d gates.' % (
        start/10,held['rows'][-1][16],held['rows'][-1][15]))

def create():
    winner=json.loads(Path('cases.json').read_text())[0]
    seed=winner['policy']
    file=Path(f'scores/staticpos-{seed}.csv')
    with file.open() as rows:
        [entry]=[r for r in csv.DictReader(rows) if float(r['speed'])==winner['speed']
                 and int(r['gap'])==winner['span'] and int(r['course'])==winner['seed']]
    assert int(entry['seed'])==seed and int(entry['start'])==winner['start']
    held=replay(Fleet(),*components('staticpos',seed),entry)
    check(winner,held)
    Path('held.json').write_text(json.dumps(held,separators=(',',':')))

if __name__=='__main__':create()
