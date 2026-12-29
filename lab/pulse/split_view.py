"""Describe the forced training action in the two-flight viewer."""
from pathlib import Path
import json
from bounded.player import page

ROOT=Path('pulse/example')

def show(doc,runs,dest=Path('branch.html')):
    t=doc['tick']/10
    a,b=[doc['runs'][k] for k in ('stay','change')]
    g=a['decision']['passed']
    assert [c['controller'] for c in runs]==['stay','change']
    assert a['decision']==b['decision'] and a['final'][1:3]==[3,g] and b['final'][1:3]==[1,8]
    assert a['decision']['adviceAtThisState']==0 and doc['value']>0
    assert a['decision']['age'][0]>.2 and a['decision']['inSamplePrediction'][1]>.005
    x,y=a['crossings'][g],b['crossings'][g]
    assert x[4]<0<y[4] and y[0]>t+.2
    event=min(x[0],y[0])
    age=a['decision']['age'][0]
    detail=(f'I found one example among 14,531 decisions in the joint pilot’s training set where the change '
        f'altered whether the drone failed within 1.6 s. At {t:.2f} s I increased the normalized '
        f'forward command by {doc["value"]:.2f} for two ticks, then let the same controller finish. '
        f'The trained rule would have blocked this increase. The most recent gate measurement was {age:.1f} s old. '
        f'Neither flight counts toward the race results.')
    page(runs,dest,detail)
    src=dest.read_text(encoding='utf8')
    def change(before,after):
        nonlocal src
        assert src.count(before)==1,before
        src=src.replace(before,after)
    change('One course, two pilots','One pilot, two commands')
    change('Same race, two pilots','Two commands in training')
    change('Left pilot</label>','Left flight</label>')
    change('Right pilot</label>','Right flight</label>')
    change('About this race</h2>','Training replay</h2>')
    change('About this race</button>','Training replay</button>')
    change('Change either pilot to compare at the same instant. Drag the scene to orbit both drones.',
        f'Both flights are identical up to {t:.2f} s. I force a higher forward command for 0.2 s in the flight labelled “Change”.')
    change('The lead refers to the last gate both pilots cleared.',
        'Clearance is the distance to the rim at the gate plane, less the 10 cm allowance for the drone.')
    change("$('jump').textContent=a.span?'Replay the gap':'No forced gap'",
        "$('jump').textContent='Replay the decision'")
    change("$('jump').onclick=()=>start(true,current('left').start/10-.35)",
        f"$('jump').onclick=()=>start(true,{t-.35:.2f})")
    change("  const end=horizon()\n  $('clock')",
        f"""  const stage = t<{t} ? 'Same flight until {t:.2f} s' :
      t<{t+.2:.3f} ? 'Extra forward input · 0.2 s' : t<{event:.7f} ?
      'Back to the same pilot' : t<{max(x[0],y[0]):.7f} ? 'First crossing at gate {g+1}' :
      'Gate {g+1} · '+[current('left'),current('right')].map(c=>{{
        const m=c.crossings[{g}][4]*100
        return (m>=0?'+':'−')+Math.abs(m).toFixed(1)+' cm'
      }}).join(' / ')
  $('lead').textContent=stage
  const end=horizon()
  $('clock')""")
    dest.write_text(src,encoding='utf8')

def run():
    def read(f):return json.loads((ROOT/f).read_text(encoding='utf8'))
    show(read('case.json'),[read('stay.json'),read('change.json')])

if __name__=='__main__':run()
