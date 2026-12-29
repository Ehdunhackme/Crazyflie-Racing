"""Collect successful worker durations. No private machine identifiers."""
import csv,json
from pathlib import Path
from course import SEEDS
from planning_cost import summarize_budget
from student_scores import training

def scores():
    # Each pair ran concurrently in two single-core CPU scopes. Include the
    # logged checks and additional simulation passes inside those batches.
    batches=[]
    for name in ('main',*(f'set{i}' for i in range(1,7))):
        for lane in [1,2]:
            f=Path('compute')/f'{name}-{lane}.timing'
            assert f.with_suffix('.ok').read_text().strip()=='complete'
            label,wall,user,system=f.read_text().strip().split(',')
            assert label==f.stem
            row=dict(batch=name,worker=lane,elapsed_s=float(wall),cpu_s=float(user)+float(system))
            assert 0<row['elapsed_s'] and row['cpu_s']>0
            batches.append(row)
    gpu=[]
    for seed in SEEDS:
        f=Path(f'dreamer-{seed}')
        with (f/'scores.csv').open() as h:
            assert sum(1 for q in csv.DictReader(h) if int(q['seed'])==seed)==5120
        run,dt,peak=map(int,(f/'evaluation.csv').read_text().strip().split(','))
        assert run==seed and dt>0 and peak>0
        gpu.append(dict(seed=seed,elapsed_s=dt/1.e9,peak_mib=peak))
    return dict(workers=batches,dreamer=gpu,
                worker_s=sum(q['elapsed_s'] for q in batches),
                cpu_s=sum(q['cpu_s'] for q in batches),
                dreamer_s=sum(q['elapsed_s'] for q in gpu))

def main():
    recorded=Path('run-record.json')
    record=json.loads(recorded.read_text())
    record['hardware'].update(confirmation='AMD EPYC 7J13, Linux x86-64, two independent single-core workers, PyTorch 2.6 CPU, MuJoCo 3.3.7',
                             dreamer_confirmation='NVIDIA A100-SXM4-40GB, JAX 0.4.33')
    record['final_grid']=summarize_budget()
    record['students']=training()
    record['confirmation']=scores()
    record['confirmation_note']=(
        'CPU seconds use the sum of process user and kernel time for the fourteen completed CPU jobs. '
        'Worker seconds sum elapsed times across both workers, which ran concurrently. '
        'Workers had single-core affinity and low priority. The memory ceiling checked for these '
        'CPU workers was 2 GiB each. A requested 75 percent quota was absent in the kernel '
        'controller. The effective CPU limit was one logical CPU per worker. '
        'Includes calibration, historical replays, capture and on-policy forecasts inside those jobs. '
        'Excludes setup, preflight, retries, analysis and video rendering. '
        'Dreamer evaluation times include startup, compilation and process exit for each seed. '
        'GPU peaks are device memory samples every three seconds.')
    for name in ('final_grid','students','confirmation','confirmation_note'):
        if name in json.loads(recorded.read_text()):
            assert json.loads(recorded.read_text())[name]==record[name]
    recorded.write_text(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False)+'\n',
                        encoding='utf8',newline='\n')
    print('Validation starts',sum(q['starts'] for q in record['final_grid']['grid'].values()))
    print('Student fit seconds',round(sum(q['elapsed'] for q in record['students'].values()),3))
    print('Confirmation', {k:round(v,3) for k,v in record['confirmation'].items() if k.endswith('_s')})

if __name__=='__main__':main()
