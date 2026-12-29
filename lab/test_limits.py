"""Test the command-side motor reserve on disjoint development races."""
from racer import *
from governor import reserve
from functools import partial
def run():
    sim=Fleet();sim.lib.set_gate_speed(C.c_double(2.))
    w,net,p=components('refined',62,original=True)
    with open('preview/reserve.csv','w',newline='') as f:
        log=csv.writer(f)
        log.writerow(['base','threshold','span','n','ok','gates','bounds','miss','time','interventions','maxreduction'])
        for span in (16,20):
            for base in (1140000000,1142000000,1144000000,1146000000):
                for threshold in [.45,.395]:
                    changes=[]
                    def apply(s,a,lib):
                        b=reserve(s,a,lib,threshold)
                        delta=(b-a).norm(dim=1).numpy()
                        changes.extend(delta[delta>0].tolist())
                        return b
                    r,_=race(sim,w,net,base,.12,starts(base),np.full(N,span),p,guard=apply)
                    ok=r[:,1]==1
                    row=[base,threshold,span,len(r),int(ok.sum()),int(r[:,2].sum()),int((r[:,1]==2).sum()),
                         int((r[:,1]==3).sum()),float(r[ok,3].mean()),len(changes),max(changes+[0.])]
                    log.writerow(row);f.flush();print(*row,flush=True)
if __name__=='__main__':run()
