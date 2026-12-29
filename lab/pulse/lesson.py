"""Bundle the exact pace fit and one set of logged branches, using only PyTorch."""
from pathlib import Path
import ast,hashlib,json,zipfile
from .lock import DIR,h,verify
from .fit import check

HEADER='''"""Fit the speed correction on the simulated joint pilot's logged decisions."""
from pathlib import Path
from typing import NamedTuple
import argparse,csv,json,math,hashlib
import torch
from torch import nn
from torch.nn import functional as F'''

COMMAND='''
def get(path):
    return torch.load(path,map_location='cpu',weights_only=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("fit"),help="new directory to create")
    p.add_argument("--strict",action="store_true",help="also require bitwise identical weights")
    args=p.parse_args()
    root=Path(__file__).resolve().parent
    for line in (root/"SHA256SUMS").read_text(encoding="utf8").splitlines():
        key,relative=line.split("  ",1)
        data=root/relative
        if data.resolve().parent!=root or data.is_symlink():
            raise ValueError("Use files from the unmodified archive.")
        if hashlib.sha256(data.read_bytes()).hexdigest()!=key:
            raise ValueError("Changed input "+relative)
    if args.out.exists() or args.out.is_symlink():
        p.error("Pick a new --out folder")
    torch.set_num_threads(1)
    ref=json.loads((root/"record.json").read_text(encoding="utf8"))
    examples,stop=[Pair(**get(root/(f+".pt"))) for f in ("train","stop")]
    print(f"Fitting {len(examples.obs):,} decisions, selecting on {len(stop.obs):,}.")
    assert len(examples.obs)==ref["train"] and len(stop.obs)==ref["count"]
    args.out.mkdir()
    stats=train(ref["seed"],args.out,examples,stop)
    a=get(args.out/"selected.pt")
    b=get(root/"reference.pt")
    assert set(a)==set(b)
    assert all(torch.isfinite(t).all() for t in a.values())
    exact=all(torch.equal(a[k],b[k]) for k in a)
    print(f"Selected update {stats['selected']:,} of {STEPS:,}. Recorded {ref['selected']:,}.")
    print("Early stopping set          MAE (ms)   Signs right on changes over 5 ms")
    for key,tag in (("zero","Predict zero"),("constant","Average for that sign"),("learned","Neural network")):
        m=stats[key]
        print(f"{tag:<25} {m['absoluteMs']:>8.2f}    {m['correct']:,} / {stats['nontrivial']:,}")
    print("Every trained tensor equals the recorded one:",exact)
    stats["sameTensors"]=exact
    stats["torch"]=str(torch.__version__)
    (args.out/"report.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+chr(10),encoding="utf8")
    if args.strict and not exact:raise SystemExit("Training completed but the weights differ.")

if __name__=="__main__":main()'''

def parts(path,symbols,locked):
    assert locked[path]==h(path)
    s=Path(path).read_text(encoding='utf8')
    lines=s.splitlines()
    got={}
    for node in ast.parse(s).body:
        if isinstance(node,ast.Assign):
            name=getattr(node.targets[0],'id',None)
        else:
            name=getattr(node,'name',None)
        if name not in symbols:continue
        start=min([node.lineno]+[d.lineno for d in getattr(node,'decorator_list',())])
        assert name not in got
        got[name]='\n'.join(lines[start-1:node.end_lineno])
    return '\n\n'.join(got[k] for k in symbols)

def main():
    parent=verify('training')
    coeff=parent['sha256']
    folders=DIR/'trained/joint-62'
    report=check('joint',62)
    texts=[HEADER,parts('tempo/branch.py',('Pair',),coeff),
        parts('tempo/command.py',('D','Advantage'),coeff),
        parts('tempo/fit.py',('STEPS','BATCH','huber','chosen','diagnostics','train'),coeff),COMMAND]
    program='\n\n'.join(texts)+'\n'
    ast.parse(program)
    data={('reference.pt' if name=='selected.pt' else name):(folders/name).read_bytes()
        for name in ('train.pt','stop.pt','selected.pt','record.json')}
    data.update({'learn.py':program.encode('utf8'),'README.md':(DIR/'EXERCISE.md').read_bytes()})
    hashes=''.join(hashlib.sha256(b).hexdigest()+'  '+k+'\n' for k,b in data.items())
    data['SHA256SUMS']=hashes.encode()
    tmp=Path('train-pace.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,content in data.items():
            entry=zipfile.ZipInfo(name,date_time=(2026,12,28,0,0,0))
            entry.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(entry,content)
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None and dict((n,z.read(n)) for n in z.namelist())==data
    print(report['params'],'parameters,',report['train'],'training examples,',tmp.stat().st_size,'bytes')
    tmp.replace('train-pace.zip')

if __name__=='__main__':main()
