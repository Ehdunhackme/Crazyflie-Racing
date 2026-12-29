"""Private-to-this-experiment blocks, checked by exact course identifiers."""
from crossgate import layouts as earlier
from bounded.split import ids,layouts,previously_used,SEEDS,GRID,PRIMARY

DIAGNOSTIC=tuple(422008513+2000000*i for i in range(8))
DEVELOP=tuple(440008513+2000000*i for i in range(6))
TUNE=tuple(454008513+2000000*i for i in range(8))
TEST=tuple(472008513+2000000*i for i in range(16))

def check():
    from branches.signals import HELD
    from branches.preview_grid import PREP,NOMINATION
    e=earlier
    old=previously_used()|ids((*e.TRAIN,*e.DEV,*e.SELECT,*e.FINAL,*e.COLLECT,
             *e.CHOOSE,*e.PILOT,*HELD,*PREP,*NOMINATION,*e.DIAGNOSTIC,*e.DEVELOP,*e.TUNE,*e.TEST))
    for label,group in zip(('forecast','dev','selection','test'),(DIAGNOSTIC,DEVELOP,TUNE,TEST)):
        cells=ids(group)
        assert cells.isdisjoint(old) and len(cells)==128*len(group),sorted(cells & old)[:10]
        print(label,len(cells),'disjoint from',len(old))
        old|=cells

if __name__=='__main__':check()
