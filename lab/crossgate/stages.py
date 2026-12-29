"""Read only terminal telemetry. No feedback to the controller."""
from base64 import b64decode
import numpy as np
def split_time(logs,meta):
    a=np.frombuffer(b64decode(logs['passTicks'],validate=True),dtype='<u2').reshape(128,8)
    assert np.array_equal(a>0,np.arange(8)<meta[:,2:3])
    finished=meta[:,1]==1
    assert np.array_equal(a[finished,7],np.rint(meta[finished,3]*200))
    return a
