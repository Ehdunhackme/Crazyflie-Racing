"""Verify the selected gate-five miss and the two repeated test prefixes.

This is a read-only analysis of the archived run. The two forecast errors
use gate positions at the predicted times. The margin uses actual crossing
time, the simulated gate radius and a 10 cm allowance.
"""
import csv
import hashlib
import math
from pathlib import Path
from .figure import read, sha, evaluate_frame

ROOT = Path(__file__).resolve().parent


def check_restarts():
    doc = read(ROOT / 'restarts.json')
    assert doc['manifest'] == sha(ROOT / 'test.json')
    n = 0
    for record in doc['records']:
        path = ROOT / record['file']
        assert sha(path) == record['fullSHA256']
        with path.open('rb') as file:
            prefix = file.read(record['prefixBytes'])
        assert hashlib.sha256(prefix).hexdigest() == record['prefixSHA256']
        assert prefix.count(b'\n') == record['repeatedStarts'] + 1
        n += record['repeatedStarts']
    assert n == doc['repeatedStarts']
    print(f"{n:,} starts match the interrupted CSV prefixes.")


def inspect():
    sample = read(ROOT / 'miss/example.json')
    name = sample['primary']
    clip_file = ROOT / 'miss' / (name + '.json')
    trace = read(clip_file)
    optics = read(ROOT / 'optics-miss.json')
    assert optics['replay'] == sha(clip_file)
    assert optics['test'] == sha(ROOT / 'test.json')
    assert (optics['seed'], optics['course']) == (sample['seed'], sample['course'])
    race = ROOT / 'races' / f"{name}-{sample['seed']}.csv"
    assert read(race.with_suffix('.json'))['digest'] == sha(race)
    with race.open(newline='') as file:
        matches = [r for r in csv.DictReader(file)
                   if int(r['course']) == sample['course']
                   and float(r['speed']) == sample['speed']
                   and int(r['gap']) == sample['gap']]
    assert matches == [sample['records'][name]]
    row = matches[0]
    assert int(row['result']) == 3
    index = int(row['gates'])
    t, y, z, radius, clearance = trace['crossings'][index]
    assert math.isclose(radius - 0.10 - math.hypot(y, z), clearance, abs_tol=1e-6)
    assert abs(clearance - float(row['miss_margin'])) < 1e-6
    assert 0.0 <= float(row['time']) - t <= 0.005001
    assert sample['start'] == optics['start'] == trace['start']
    assert sample['gap'] == optics['span'] == trace['span']
    back = sample['start'] + sample['gap']
    frames = optics['frames']
    assert all(mask == [112 * 84 * 10] for mask in trace['images'][sample['start']:back])
    assert frames[back]['first']['age'] == 0 and len(trace['images'][back]) > 1
    assert all(abs(f['applied'][1] + 1) < 1e-6 for f in frames[back:])
    print(f"Gate {index+1}. Camera recovered at {back/10:.1f} s, "
          f"lateral velocity {frames[back]['speed'][1]:.2f} m/s. "
          f"{len(frames)-back} requests within 1e-6 of the lateral limit.")
    log = trace['motion']
    valid = []
    for f in frames[back-1:]:
        assert f['first']['number'] == index + 1
        obs = evaluate_frame(log, trace['crossings'], f)
        # Some forecasts end after the simulator stopped. Never extrapolate
        # the ground truth past the recorded trajectory.
        if obs is not None:
            valid.append((f['tick'], obs))
            print(f"At {f['tick']/10:.1f} s, expected crossing at "
                  f"{obs['time']:.4f} s, in-plane error {100*obs['plane']:.1f} cm.")
    assert [f for f, _ in valid] == [40, 44]
    print(f"Crossed the plane at {t:.4f} s with {100*clearance:+.1f} cm clearance.")


if __name__ == '__main__':
    check_restarts()
    inspect()
