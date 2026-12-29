"""MuJoCo batched simulation adapter. Each simulator uses a separate MuJoCo data object."""
import ctypes as C, json, os, sys, time, csv, shutil
from pathlib import Path
import numpy as np
import torch
from torch import nn
torch.set_num_threads(2)
torch.set_num_interop_threads(1)

class Fleet:
    def __init__(self,n=128):
        self.n=n
        lib=Path(os.environ.get("RACE_DLL","race.dll")).resolve()
        if os.name=="nt":
            import mujoco
            self.paths=[os.add_dll_directory(str(Path(mujoco.__file__).parent))]
            if shutil.which("g++"): self.paths.append(os.add_dll_directory(str(Path(shutil.which("g++")).parent)))
        self.lib=C.CDLL(str(lib))
        self.obs=np.zeros((n,22),np.float32)
        self.meta=np.zeros((n,6),np.float32)
        if not self.lib.init_sim(n,1,None):raise RuntimeError("MuJoCo initialization failed")
    def sensor(self,kind=1,loss=0.):
        self.lib.sensor(kind,C.c_double(loss))
    def dump(self,labels=False):
        a=torch.empty(self.n,17+8*6)
        self.lib.read_state(C.c_void_p(a.data_ptr()))
        if not labels:return a
        y=torch.empty(self.n,8,6)
        self.lib.targets(C.c_void_p(y.data_ptr()))
        return a,y
    def window(self,first,span):
        a=np.ascontiguousarray(first,np.int32);b=np.ascontiguousarray(span,np.int32)
        assert a.size==b.size==self.n==128
        self.lib.mask_window(C.c_void_p(a.ctypes.data),C.c_void_p(b.ctypes.data))
    def photo(self,i):
        img=np.zeros((84,112),np.uint8)
        tracks=np.zeros((8,6))
        self.lib.photo(i,C.c_void_p(img.ctypes.data),C.c_void_p(tracks.ctypes.data))
        return img,tracks
    def gust(self,accel,start=-1.):
        self.lib.set_gust(C.c_double(accel),C.c_double(start))
    def reset(self,seed,level):
        self.lib.begin_batch(C.c_void_p(self.obs.ctypes.data),seed,C.c_double(level))
        return torch.from_numpy(self.obs)
    def advance(self,a,auto=True,speed=0.):
        assert a.dtype==torch.float32 and a.shape==(self.n,3) and a.is_contiguous()
        self.lib.batch(C.c_void_p(a.data_ptr()),C.c_void_p(self.obs.ctypes.data),C.c_void_p(self.meta.ctypes.data),int(auto),C.c_double(speed))
        return torch.from_numpy(self.obs)
    def record(self,i):
        d=np.zeros(49)
        self.lib.record(i,C.c_void_p(d.ctypes.data))
        return d

def mlp(out,scale):
    net=nn.Sequential(nn.Linear(22,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,out))
    for m in net:
        if isinstance(m,nn.Linear):
            nn.init.orthogonal_(m.weight,gain=1.414)
            nn.init.zeros_(m.bias)
    nn.init.orthogonal_(net[-1].weight,gain=scale)
    return net
