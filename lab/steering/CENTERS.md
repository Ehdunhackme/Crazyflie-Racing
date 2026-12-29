# What came back soon enough to matter?

At the last gate the one-step command check changed six commands, starting at 6.2 s. This was the one recovery on the selected validation blocks. The pilot had missed by 2.47 cm. It crossed with 11.46 cm left after the 10 cm body allowance. The four-step version had 5.22 cm to spare. On the other layout the two flights missed gate five by 3.54 cm and 0.31 cm. The earlier check didn't catch either. It changed nothing on one flight and first intervened less than 7 ms before crossing on the other.

I then replayed all 13 batches that contained one or more misses of the joint controller during refit validation. Every batch matched its original statistics. I recorded 39,751 combinations of gate, flight and operator decision. In the earliest window 58 successful crossings fell outside the first two detected targets. I excluded those 58 from the error calculation.

## About 0.7 seconds before reaching each gate

For each recorded estimate I used a fixed offset of seven ticks from the rounded-up crossing time. This puts a decision 0.6 to 0.7 s before the true crossing. I took the positions I would have aimed at if I knew the exact crossing time and compared them to the true gate center. I show the part of the data with 6–12 detections and the last one at least 0.4 seconds old. Units are centimeters. The threshold varies with the actual opening. This table counts **target errors**, even when the flight was successful.

| Pull toward middle | Mean on 1,284 passes | 99th percentile | Outside on passes | Outside on 10 misses |
|---|---:|---:|---:|---:|
| None | 12.95 | 53.87 | 3 | 8 |
| 1/4 | 15.82 | 48.08 | 0 | 7 |
| 1/2 | 21.36 | 45.93 | 0 | 5 |
| 3/4 | 27.87 | 47.39 | 0 | 4 |
| All | 34.94 | 54.43 | 0 | 3 |

These ten missed approaches involve only six course/gate combinations. The 1,284 passed approaches cover 571 combinations. The set was intentionally enriched for failures. In the guarded pilot on the two repeated gate-five misses, the halfway point 1.0–1.1 s before crossing moved the target error from 76.2 to 65.5 cm on one and from 46.1 to 49.4 cm on the other. When the image became reliable, the middle could be far from the true opening. Applying the same change to every prediction would sacrifice accuracy for a handful of examples.

I kept the original aim point. I use the error allowance already predicted by the model in the next pacing experiment. I don't condition that experiment on knowing which tracks were difficult. Replay output is development evidence only.

## Files

- restore.py, commands.csv and outcomes.csv follow the three original losses at 10 Hz. The command log contains the proposal and the command after the steering check.
- middle.py and middle.csv repeat the measurements described in MIDDLE.md. They run the same controller for each original 128-lane block before using future labels. The mispredictions of the recorded missed approaches are compared with the earlier flight logs.
- center_counts.py independently checks the three windows and the changed membership of the outside counts from the saved measurements. Run `python -m steering.center_counts`. The complete rows, including other groups and time offsets, are in center_counts.csv.

Run restore and middle only in a clean copy with their output files absent. Use the same scoring library and Python 3.11 environment as for refit.
