"""Save MuJoCo history for paired, action-level actor training only."""
import os
from pathlib import Path
import numpy as np
from fleet import Fleet

def branch_path():
    return Path(os.environ.get('BRANCH_DLL','branches/fork.dll' if os.name=='nt' else 'branches/fork.so')).resolve()

class Branch(Fleet):
    def __init__(self):
        default=os.environ.get('RACE_DLL')
        lib=str(branch_path())
        if default:assert Path(default).resolve()!=Path(lib)
        os.environ['RACE_DLL']=lib
        try:super().__init__()
        finally:
            if default:os.environ['RACE_DLL']=default
            else:del os.environ['RACE_DLL']
        self.saved=None
    def save(self):
        assert self.lib.stash_batch()==self.n
        self.saved=(self.obs.copy(),self.meta.copy())
    def restore(self):
        assert self.saved is not None and self.lib.restore_batch()==self.n
        np.copyto(self.obs,self.saved[0])
        np.copyto(self.meta,self.saved[1])
    def close(self):
        self.lib.free_stash()
        self.saved=None
