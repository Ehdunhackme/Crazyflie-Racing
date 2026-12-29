"""Shared constants for the held-out race suite. No parameter selection."""
import numpy as np
PILOT_BASES=(1410000000,1430000000,1450000000,1470000000)
BASES=(1510000000,1530000000,1550000000,1570000000)
CALIBRATION_BASES=(1644000000,1646000000,1648000000,1650000000)
CONDITIONS=((0.,0),(0.,10),(0.,16),(0.,20),(2.,0),(2.,10),(2.,20),(1.,16),(1.5,16),(2.,16))
SEEDS=(62,63,64,65,66)
HEADER=['mode','seed','course','speed','gap','start','result','gates','time','x','miss_margin']
def starts(base):
    return np.random.default_rng(base).integers(18,45,128)
def emit(log,sim,mode,seed,base,speed,span):
    import ctypes as C
    first=starts(base)
    for i,r in enumerate(sim.meta):
        assert int(r[1]) in (1,2,3,4)
        margin=''
        if int(r[1])==3:
            hits=np.zeros((8,5),np.float64)
            sim.lib.crossings(i,C.c_void_p(hits.ctypes.data))
            margin=round(hits[int(r[2]),4],6)
            assert margin<=0.
        log.writerow([mode,seed,base+i*7211,speed,span,first[i],int(r[1]),int(r[2]),
                      round(float(r[3]),4),round(sim.record(i)[1],6),margin])
