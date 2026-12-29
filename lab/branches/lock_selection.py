from pathlib import Path
from bounded.lock import freeze,verify
from .courses import check
from .check_fit import warm,trained

def commit():
    check()
    warm()
    trained()
    records=['bounded/ranking.py','branches/lineage.py','branches/select.py','branches/SELECTION.md',
             'branches/lock_selection.py']
    for label in ('actors','warm','m_updates'):
        records.extend(verify(label)['sha256'])
        records.append('bounded/'+label+'.json')
    freeze('m_select',records)
if __name__=='__main__':commit()
