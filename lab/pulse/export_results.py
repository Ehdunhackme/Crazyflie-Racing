"""A single, readable CSV per comparison. No fitting or model selection."""
import csv,json,hashlib
from pathlib import Path

def key(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def lower_upper(name,ci):
    lo,hi=(None,None) if ci is None else ci
    return {name+'_lo95':lo,name+'_hi95':hi}

def summaries(raw,web):
    base=raw['main']
    assert web.get('main',web.get('method'))==base
    assert raw['seeds']==list(range(62,67)) and raw['layouts']==2048 and raw['draws']==5000
    for panel,table in zip(raw['panels'],web['panels'],strict=True):
        assert (panel['speed'],panel['gap'])==(table['speed'],table['gap'])
        ref=panel['scores'][base]
        for k,item in zip(panel['order'],table['rows'],strict=True):
            assert k==item['id']
            m=panel['scores'][k]
            assert all(m[key]==item[key] for key in ('n','total','finished','pct','gates','seconds','forward','t90'))
            assert m['finished']+m['missed']+m['bounds']+m['timeout']==m['n']
            assert m['layouts']*m['seeds']==m['n']==10240
            x=panel['paired'][base].get(k,{})
            if k!=base:
                assert x and x['both']+x['won']==ref['finished'] and x['both']+x['lost']==m['finished']
                assert x['delta']==item['pair']['delta']
            else:assert not x and item['pair'] is None
            course=m['byCourse']
            assert m['perSeed']==item['perSeed'] and course==item['byCourse']
            assert sum(m['perSeed'])==m['finished']
            assert sum(course['failureCounts'])==m['layouts']
            assert course['anyFailure']==m['layouts']-course['failureCounts'][0]
            assert sum(i*x for i,x in enumerate(course['failureCounts']))==m['n']-m['finished']
            yield dict(peak_gate_m_s=panel['speed'],blackout_s=panel['gap'],method=k,label=item['name'],
                training_seeds=m['seeds'],courses=m['layouts'],starts=m['n'],total_gates=m['total'],
                brake_calls=m['commands']['braked'],decisions=m['commands']['decisions'],
                **{k:m['commands'].get(k) for k in ('pace_eligible','pace_throttle','pace_slow','pace_blocked',
                    'pace_changed','pace_steerCheck','pace_steered')},
                mean_gates=m['gates'],sd_mean_gates_across_seeds=m['gateSD'],**lower_upper('mean_gates',m['gatesCI']),
                finishes=m['finished'],misses=m['missed'],state_limit=m['bounds'],timeouts=m['timeout'],
                failed_courses_at_least_one_fit=course['anyFailure'],
                failed_course_rate_upper95_pct=100.*course['upper95'],
                **{f'finishes_seed_{s}':x for s,x in zip(raw['seeds'],m['perSeed'],strict=True)},
                finish_pct=m['pct'],**lower_upper('finish_pct',m['finishCI']),
                mean_forward_speed_finishers_m_s=m['forward'],mean_finishers_s=m['seconds'],
                all_start_t50_s=m['t50'],all_start_t90_s=m['t90'],**lower_upper('all_start_t90_s',m['t90CI']),
                all_start_t95_s=m['t95'],ref=base,only_ref_finished=x.get('won'),only_method_finished=x.get('lost'),
                both_finished=x.get('both'),paired_ref_minus_method_s=x.get('delta'),
                **lower_upper('paired_ref_minus_method_s',x.get('timeCI')),ref_minus_method_t90_s=x.get('delta90'),
                **lower_upper('ref_minus_method_t90_s',x.get('paired90CI')),
                bootstrap_draws=raw['draws'],draws_both_finite_t90=x.get('paired90N'))

def export():
    folder=Path('pulse')
    file=folder/'results.json'
    raw=read(file)
    web=read(folder/'article.json')
    assert web['source']==key(file)
    rec=list(summaries(raw,web))
    assert sum(row['starts'] for row in rec)==web['starts']==raw['attempts']
    target=Path('pulse-results.csv')
    with target.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rec[0]))
        w.writeheader()
        w.writerows(rec)
    with target.open(encoding='utf8',newline='') as f:
        saved=list(csv.DictReader(f))
        for row,stored in zip(rec,saved,strict=True):
            assert {k:('' if v is None else str(v)) for k,v in row.items()}==stored
    print(target,len(saved),'rows covering',raw['attempts'],'flights')

if __name__=='__main__':
    export()
