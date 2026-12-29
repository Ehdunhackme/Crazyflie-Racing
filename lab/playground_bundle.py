"""Build a small offline transfer archive, without any SDK calls."""
from race_twin import *
import shutil
from test_playground import run
from verify_twin import verify

def build():
    case=json.loads((HOME/'cases.json').read_text())[0]
    dst=HOME/'playground'
    export(case,dst)
    verify(case,dst)
    run(dst)
    for filename in ['playground.py','PLAYGROUND.md']:
        shutil.copyfile(HOME/filename,dst/filename)
    with zipfile.ZipFile(HOME/'cyberwave-replay.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in ('playground.py','PLAYGROUND.md','race-twin.zip','joints.csv','replay.json'):
            z.write(dst/f,f)
    with zipfile.ZipFile(HOME/'cyberwave-replay.zip') as z:assert z.testzip() is None
if __name__=='__main__':build()
