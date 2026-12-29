"""Disjoint layout IDs for a control-limit follow-up. No optimizer imports here."""
import csv
from pathlib import Path
from course import SEEDS,BASES,PILOT_BASES,CALIBRATION_BASES,starts
from arcs import BASES as AMPLITUDE
from verification import EXTRA

# Each value denotes a block of 128 IDs b+7211*i, 0 <= i < 128.
# Each policy seed trains on the same courses, with different search directions.
TRAIN=tuple(18010711+1250000*i for i in range(48))
DEV=tuple(84010711+2000000*i for i in range(6))
SELECT=tuple(97010711+2000000*i for i in range(8))
FINAL=tuple(175010711+2000000*i for i in range(16))
GRID=((2.,16),(2.,20),(2.,10),(2.,0),(1.,16),(1.5,16))
PRIMARY=GRID[0]
def layouts(blocks):
    return [(b+7211*i,int(t)) for b in blocks for i,t in enumerate(starts(b))]
def ids(blocks):
    return {b+7211*i for b in blocks for i in range(128)}

def previously_used():
    prior=ids((*PILOT_BASES,*BASES,*EXTRA,*CALIBRATION_BASES,*AMPLITUDE))
    def add(b):
        prior.update(ids([b]))
    def add_rows(name,column='base'):
        with Path(name).open(encoding='utf-8') as stream:
            for row in csv.DictReader(stream):
                n=int(row[column])
                if column=='course':prior.add(n)
                else:add(n)
    # Take the union of all main and earlier splits in validate.split().
    for name in ('observations.csv','preview/reserve.csv','preview/gradient-screen.csv'):
        add_rows(name)
    for name in ('range-test.csv','historical-small.csv','historical-large.csv','launch-diagnostic.csv'):
        add_rows(name,'course')
    for seed in (61,*SEEDS):
        for i in range(8):add(620000000+seed*30000000%400000000+i*1500000)
    for seed in SEEDS:
        for mode in ('flight','motion','ppo'):
            for fp in ('search','selection'):
                add_rows(f'{mode}-{seed}/{fp}.csv')
        for i in range(12):add(1700000000+(seed-62)*26000000+i*2000000)
    for i in range(4):add(1840000000+i*2000000)
    for seed,steps in ((19,260),(49,120)):
        for i in range(steps+1):add(seed*100000+i)
    for b in (840838,8765432,416000000,383000000,386000000,1322000000,1326000000,1330000000,
              1334000000,1338000000,1063000000,1065000000,1074000000,1870000000,1890000000,
              1140000000,1142000000,1144000000,1146000000,
              1150000000,1152000000,1154000000,1156000000,
              1170000000,1172000000,1174000000,1176000000,
              2050000000,2060000000,2070000000,2080000000,
              1100000000,1102000000,1104000000,1106000000,
              1110000000,1112000000,1114000000,1116000000):
        add(b)
    for folder in ('preview/safety','sensitivity'):
        for path in Path(folder).glob('*.csv'):add_rows(path)
    return prior
def check():
    prior=previously_used()
    known=set(prior)
    for label,group in zip(('updates','development','validation','confirmation'),(TRAIN,DEV,SELECT,FINAL)):
        courses=ids(group)
        assert len(courses)==128*len(group)
        assert courses.isdisjoint(known),(label,min(courses&known))
        known.update(courses)
        print(label,len(courses),min(courses),max(courses))
    print('No overlap with',len(prior),'previous IDs checked.')
if __name__=='__main__':check()
