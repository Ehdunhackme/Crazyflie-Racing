"""Make a compact, spreadsheet-readable view of the paired race audit."""
from pathlib import Path
import csv,json

def make():
    study=json.loads(Path('audit.json').read_text())
    extra=study['revision']['verification']
    out=Path('race-results.csv')
    count=0
    with out.open('w',newline='',encoding='utf8') as f:
        wr=csv.writer(f)
        wr.writerow(['panel','gate_peak_m_s','blackout_s','controller','runs_per_layout','starts',
            'total_gates','mean_gates','finishes','finish_pct','mean_finisher_speed_m_s','mean_finisher_time_s',
            't90_s','paired_finishes','gate_diff_lo','gate_diff_hi','finish_diff_lo_pp','finish_diff_hi_pp',
            'paired_time_diff_s','paired_time_lo_s','paired_time_hi_s','missed_gate','out_of_bounds','timeout'])
        def ci(d,key):return d.get(key) or [None,None]
        panels=[('main',row) for row in study['conditions']]
        panels+=[(f"swing_{row['scale']:.1f}x",dict(row,speed=2.,gap=1.6))
                 for row in study['revision']['excursion']['panels']]
        # 1.6 and 2 s are reruns of the main sweep, never count them twice.
        for row in study['revision']['blackout']['rows']:
            data=study['revision']['blackout']
            scores={k:r for k,r in row['scores'].items() if row['gap']>2. or k in data['backup']}
            panels.append(('long_blackout',dict(row,scores=scores)))
        for panel,row in panels:
            for name,r in row['scores'].items():
                d=row['paired'].get(name,{})
                wr.writerow([panel,row['speed'] or 'original',row['gap'],name,r['seeds'],r['n'],
                    round(r['gates']*r['n']),r['gates'],r['finished'],r['pct'],r['forward'],r['seconds'],
                    r['t90'],d.get('both'),*ci(d,'gateCI'),*ci(d,'finishCI'),d.get('delta'),*ci(d,'timeCI'),r['missed'],r['bounds'],r['timeout']])
                count+=r['n']
        for row in extra:
            for name,r in row['stats'].items():
                wr.writerow(['verification',2.,row['gap'],name,len(r['perSeed']),r['n'],r['total'],r['gates'],
                    r['finished'],100*r['finished']/r['n'],r['forward'],r['mean'],r['t90'],r.get('pairs'),
                    *ci(r,'gateCI'),*ci(r,'finishCI'),r.get('dt'),*ci(r,'timeCI'),r['missed'],r['bounds'],r['timeout']])
                count+=r['n']
    rows=list(csv.reader(out.open()))
    assert all(len(r)==len(rows[0]) for r in rows)
    assert all(sum(map(int,row[-3:]))+int(row[8])==int(row[5]) for row in rows[1:])
    assert sum(int(row[5]) for row in rows[1:])==count
    print('Exported',len(rows)-1,'comparisons covering',count,'starts')
if __name__=='__main__':make()
