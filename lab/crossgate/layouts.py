"""Disjoint follow-up blocks. No flight generation here."""
import numpy as np
from pathlib import Path
from bounded.split import previously_used,ids,TRAIN,DEV,SELECT,FINAL,layouts,GRID,SEEDS,PRIMARY
from branches.courses import COLLECT,CHOOSE,PILOT

DEVELOP=tuple(322004107+2000000*i for i in range(6))
TUNE=tuple(336004107+2000000*i for i in range(8))
TEST=tuple(354004107+2000000*i for i in range(16))
DIAGNOSTIC=tuple(390004107+2000000*i for i in range(5))

def check():
    from branches.signals import HELD
    from branches.preview_grid import PREP,NOMINATION
    used=previously_used()|ids((*TRAIN,*DEV,*SELECT,*FINAL,*COLLECT,*CHOOSE,*PILOT,*HELD,*PREP,*NOMINATION))
    print('previously used or reserved',len(used))
    table={'development':DEVELOP,'tuning':TUNE,'testing':TEST,'forecasts':DIAGNOSTIC}
    for title,blocks in table.items():
        sample=ids(blocks)
        assert len(sample)==128*len(blocks)
        collision=used & sample
        assert not collision,(title,len(collision),sorted(collision)[:10])
        print(title,len(sample),min(sample),max(sample))
        used|=sample
if __name__=='__main__':check()
