"""Actor improvement shares the reserved *unopened* confirmation grid only."""
from bounded.split import TRAIN as PLAN,DEV as SCREEN,SELECT as TUNE,FINAL,ids,previously_used
from course import starts
# Reserve 26 training blocks. The fixed curriculum will use a prefix.
COLLECT=tuple(147111131+i*1050000 for i in range(26))
PILOT=tuple(112300073+i*1100000 for i in range(5))
CHOOSE=tuple(118500073+i*1050000 for i in range(6))
def check():
    used=previously_used()|ids((*PLAN,*SCREEN,*TUNE,*FINAL))
    for name,group in (('collect',COLLECT),('pilot',PILOT),('choose',CHOOSE)):
        x=ids(group)
        assert len(x)==128*len(group) and x.isdisjoint(used)
        print(name,len(x),min(x),max(x))
        used.update(x)
if __name__=='__main__':check()
