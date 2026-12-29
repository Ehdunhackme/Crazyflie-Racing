"""Check the transport logic against a simulated joint sink, with no account."""
from types import SimpleNamespace
from uuid import UUID
from pathlib import Path
import sys
from playground import LABELS,play,thin,load,HOME

ID=str(UUID(int=1))
class Sink:
    def __init__(self,labels=LABELS,mode='simulation'):
        self.uuid=ID
        self.frames=[]
        self.allowed=labels
        self.config=SimpleNamespace(runtime_mode='live',source_type='edge')
        self.mode=mode
        self.t=0.
        self.joints=self
    def twin(self,twin_id):
        assert twin_id==ID
        return self
    def list(self):return list(self.allowed)
    def set(self,frame,source_type,mode,degrees):
        assert source_type=='sim_tele' and mode=='absolute' and degrees is False
        assert tuple(frame)==LABELS
        self.frames.append(frame.copy())
    def affect(self,channel):
        assert channel=='playground'
        self.config.runtime_mode=self.mode
        self.config.source_type='sim'
    def now(self):return self.t
    def wait(self,t):
        assert t>=0.
        self.t+=t

def run(folder):
    meta,data=load(folder)
    for hz in [10,20,25]:
        sequence=list(thin(data,hz))
        for rate in [.25,.5,1.]:
            sink=Sink()
            n=play(sink,ID,sequence,rate,sink.now,sink.wait)
            assert n==len(sequence)
            assert [r[1] for r in sequence]==sink.frames
            assert sink.frames[-1]==data[-1][1]
            assert abs(sink.t-.4-meta['finish']/rate)<1e-8
    for bad in [Sink(labels=['link']),Sink(mode='live')]:
        try:play(bad,ID,sequence,1.,bad.now,bad.wait)
        except (ValueError,RuntimeError):pass
        else:raise AssertionError('Wrong runtime or asset accepted')
        assert not bad.frames
    slow=Sink()
    def delay(t):slow.t+=t+.074
    n=play(slow,ID,sequence,1.,slow.now,delay)
    assert 1<n<len(sequence) and slow.frames[-1]==data[-1][1]
    print('Nine local rate checks, late frames and two refusal checks passed')

if __name__=='__main__':run(HOME/('dev-twin' if '--dev' in sys.argv else 'playground'))
