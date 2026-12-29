"""Full median finish. Camera input and open-loop gate prediction share one clock."""
import argparse,json
from pathlib import Path
from bounded.film import preflight,validate
from .scene import film
from bounded.capture import confirm
from .lock import DIR
from .show import select

def selected():
    doc=json.loads((DIR/'test.json').read_text())
    chosen=json.loads((DIR/'demo'/'example.json').read_text())
    assert chosen==select(doc)
    primary=doc['main']
    clip=json.loads((DIR/'demo'/f'{primary}.json').read_text())
    row=chosen['records'][primary]
    confirm(clip,row)
    assert clip['label']==chosen['titles'][primary]
    assert int(row['result'])==1 and int(row['gates'])==8
    return clip
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--proof',action='store_true')
    p.add_argument('--check',action='store_true')
    options=p.parse_args()
    clip=selected()
    if options.check:
        preflight(clip)
        validate(Path('pace.mp4'),clip)
    else:film(clip,options.proof)
