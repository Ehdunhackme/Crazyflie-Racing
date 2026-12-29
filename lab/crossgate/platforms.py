"""Check the simulator, runtime and official agent independently of the policy."""
import json,sys,importlib.metadata
from pathlib import Path
from .seal import h,DIR

def backend():
    return json.loads((DIR/'backend.json').read_text(encoding='utf8'))

def inputs(sim):
    import mujoco,numpy,torch
    lib=Path(mujoco.__file__).parent/'mujoco.dll'
    return dict(python=sys.version.split()[0],mujoco=mujoco.__version__,
                torch=str(torch.__version__),numpy=numpy.__version__,
                physics=h(sim.lib._name),mujocoDLL=h(lib) if lib.is_file() else None)

def reference():
    doc=backend()
    a,b=doc['original'],doc['portable']
    assert a['inputs']==b['inputs']
    for key,record in a['runs'].items():
        assert record['outcome']==b['runs'][key]['outcome']
    return dict(python=b['platform'],mujoco=doc['deps']['mujoco'],torch=b['torch'],numpy=b['numpy'],
                physics=b['inputs']['binary'],mujocoDLL=b['inputs']['mujoco'])

def ensure_source():
    doc=backend()
    assert doc['portable']['source']==h('dreamer.py')
    root=Path('upstream')
    for rel,digest in doc['source'].items():
        f=root/rel
        if not f.is_file() or h(f)!=digest:
            raise RuntimeError(f'Missing or changed {f}. Use LF files from DreamerV3 '+doc['commit'])
    return doc['commit']

def jax_receipt():
    import jax
    assert jax.default_backend()=='cpu'
    for package,p in [('dreamer','dreamer.py'),('dreamerv3.agent','upstream/dreamerv3/agent.py'),
                      ('embodied.jax.internal','upstream/embodied/jax/internal.py')]:
        assert Path(sys.modules[package].__file__).resolve()==Path(p).resolve()
    return {k:importlib.metadata.version(k) for k in ('jax','jaxlib','ninjax','elements','optax')}

if __name__=='__main__':
    from fleet import Fleet
    info=inputs(Fleet())
    print(info,'\noriginal machine match:',info==reference())
    print('Verified upstream revision:',ensure_source())
