"""Whole courses in each split. Reuse only the observation and policy fits."""
from bounded.split import ids,previously_used,PRIMARY,SEEDS,GRID
from refit import layouts as obs

def blocks(j,n):
    return tuple(526076327+2000000*i for i in range(j,j+n))

CHECK=blocks(0,2)
LEARN=blocks(2,16)
STOP=blocks(18,4)
PILOT=blocks(22,6)
# Keep extra courses available should development pass the stated test.
EXTRA=blocks(28,16)
EVIDENCE=blocks(44,8)
SELECT=blocks(52,10)
FINAL=blocks(62,16)
CONDITIONS=(PRIMARY,PRIMARY,(2.,20),(2.,16),(1.5,16),(2.,10),(2.,16),(1.,16))
def check():
    from branches.signals import HELD
    from branches.preview_grid import PREP,NOMINATION
    e=obs.earlier
    old=previously_used()|ids((*e.TRAIN,*e.DEV,*e.SELECT,*e.FINAL,*e.COLLECT,
        *e.CHOOSE,*e.PILOT,*HELD,*PREP,*NOMINATION,*e.DIAGNOSTIC,*e.DEVELOP,*e.TUNE,
        *e.TEST,*obs.DIAGNOSTIC,*obs.DEVELOP,*obs.TUNE,*obs.TEST))
    for name,group in zip(('check','learn','stop','pilot','extra','forecast','select','test'),
                          (CHECK,LEARN,STOP,PILOT,EXTRA,EVIDENCE,SELECT,FINAL)):
        part=ids(group)
        assert len(part)==128*len(group) and not part&old,(name,sorted(part&old)[:10])
        print(name,len(part),'distinct from',len(old))
        old.update(part)

if __name__=='__main__':check()
