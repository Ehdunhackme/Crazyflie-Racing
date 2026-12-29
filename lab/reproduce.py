"""Re-run races or audit the shipped measurements, from a fresh extraction."""
from variants import ADDITIONAL,STUDENTS
import os,subprocess,sys,argparse
from pathlib import Path
from course import SEEDS

RAW=('stock','small','legacy','initial','mpc','reliable','ppo','motion','critic','flight','width')
PLAN=('refined',*ADDITIONAL,'firstplan','learned','fittedhead','sameclock','noanchor','nolateral','noprogress','nocruise','awareppo','awaremotion','tunedppo','tunedmotion','direct','fixed','planinitial','planppo','planmotion',
      'plancritic','planwidth','oldjoint','oldppo','oldmotion','noprior','noclimb','staticpos','noaim','nobias','noage','noguard','norisk')
def call(program,*args,**opts):
    env=dict(os.environ)
    for name in ('FILTER_WIDTH','FILTER_WEIGHTS','PATHWAY','EVENT_TARGET'):env.pop(name,None)
    env.update(opts)
    cmd=[sys.executable,'-B','-u',program+'.py',*map(str,args)]
    print('+',*cmd,flush=True)
    subprocess.run(cmd,env=env,check=True)

def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('task',choices=['check','summarize','build','controllers','select','students','race','media','forecast','extra'])
    ap.add_argument('--methods',choices=[*RAW,*PLAN,*STUDENTS,'previous'],nargs='+')
    ap.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
    a=ap.parse_args()
    os.environ['RACE_DLL']=str(Path(os.environ.get('RACE_DLL','race.dll' if os.name=='nt' else 'race.so')).resolve())
    if a.task=='check':call('validate','--hash');call('freeze');call('validate')
    elif a.task=='summarize':
        call('validate','--logs')
        call('earlier_results');call('score_confidence');call('verification');call('arcs');call('blackout')
        call('summarize');call('validate')
    elif a.task=='build':call('build');call('test_physics')
    elif a.task=='controllers':
        for seed in a.seeds:
            for k in ('flight','motion','critic'):call('fit',seed,PATHWAY=k)
            call('fit',seed,FILTER_WIDTH='96')
            call('ppo',seed)
    elif a.task=='select':
        if not Path('observations.pt').is_file():ap.error("Extract training-tracks.zip or gather observations before re-selection")
        call('mpc')
        call('confidence')
        for mode in ['flight','motion','ppo']:
            for seed in a.seeds:
                call('search',seed,'--steps',18,'--mode',mode)
                call('calibrate',mode,'--seed',seed,'--reselect')
    elif a.task=='students':
        if a.methods and not set(a.methods)<=set(STUDENTS):ap.error("Only distilled policies are supported")
        call('apprentice','train','--methods',*(a.methods or STUDENTS),'--seeds',*a.seeds)
    elif a.task=='race':
        for mode in a.methods or [*RAW,'previous',*STUDENTS,*PLAN]:
            if mode in STUDENTS:
                call('apprentice','race','--methods',mode,'--seeds',*a.seeds)
                continue
            if mode=='previous':call('previous');continue
            if mode=='stock':call('benchmark',mode);continue
            if a.seeds==SEEDS:call('benchmark' if mode in RAW else 'racer',mode)
            else:
                for seed in a.seeds:
                    call('benchmark' if mode in RAW else 'racer',mode,'--seed',seed)
    elif a.task=='extra':
        from verification import CONTROLLERS
        if a.methods and not set(a.methods)<=set(CONTROLLERS):ap.error("Only the preselected extra-panel controllers are supported")
        call('verification','--methods',*(a.methods or CONTROLLERS),'--seeds',*a.seeds)
        if not a.methods:
            from blackout import MODELS
            call('blackout','--methods',*MODELS,'--seeds',*a.seeds)
            call('reliability')
            call('flight_error','--run')
            from arcs import GROUP
            call('arc_build')
            call('arcs','--test')
            call('arcs','--geometry','--methods',*GROUP)
    elif a.task=='media':
        call('figures');call('save_cases');call('comparison');call('wait_cases');call('masks');call('render','--both');call('playground_bundle')
    elif a.task=='forecast':
        call('horizon');call('range_check')
if __name__=='__main__':run()
