"""Render the full median completion with only the simulated scene."""
import argparse,json
from pathlib import Path
from bounded.film import make,preflight,validate
from bounded.capture import confirm
from .locks import DIR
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
        validate(Path('delayed.mp4'),clip)
    else:make(clip,options.proof,prefix='delayed',stills='refit')
