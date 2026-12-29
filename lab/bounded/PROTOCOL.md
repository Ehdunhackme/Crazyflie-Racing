# Control limits and pace

## Timing of this follow-up

I began this after the main controller and both common-planner swaps had scored on the earlier 512 tracks in ../PROTOCOL.md. The previous results stay in the article, including the misses. The entire prior study counts as development history here, including its later verification runs. A score on the earlier test cannot select a new policy or be called a fresh measurement of that policy. See NOTES.md for the rationale.

## Data

The generator, strength of the disturbances, distance test at a crossing, actuator limits, state channels, control period and race termination are unchanged. The camera has 12% independent dropout in addition to a forced blackout. All controllers receive the same per-layout outage and initial states. Each test uses the same 128 lanes per block, course ID b + 7211 i. split.py checks the new IDs against prior training, pilot, validation and test IDs. I reserved these sets before fitting the new feedback coefficients.

| Use | First base | Stride | Blocks |
| --- | ---: | ---: | ---: |
| Paired search | 18010711 | 1250000 | 48 reserved, first 32 planned |
| Development | 84010711 | 2000000 | 6 |
| Final selection | 97010711 | 2000000 | 8 |
| Confirmation | 175010711 | 2000000 | 16 |

The five actor seeds are 62 to 66, paired with observer seeds 162 to 166. Only a pilot on previous development tracks and the new search and development blocks can inform the candidates. Fix the candidate list before opening selection. Lock the controller identities, choices, code, score functions and evaluation lists before opening confirmation. Never use any of the 2,048 confirmation layouts for fitting. The pilot deliberately reuses the older development tracks for diagnosis. Its comparisons are exploratory.

## Fixed search budget

The next feedback training uses the same GRU, actor, solver configuration, 1.7 s preview, 25% larger progress reference and 5 cm more nominal planning slack for joint, motion-only BPTT and PPO. Every actor starts from step 18 of its own original search and receives 32 iterations of 128 antithetic pairs. This is 8,192 starts per fit. Search directions, speeds, outage durations and layouts are matched across families by seed. Fit each policy independently. All inference-time parameters are fixed for an entire race.

Minimize the finish time in seconds, replacing it on failure by 11 + 0.55 times the number of unpassed gates. For each visited plane, add 14 times softplus(20 (0.31 − d))/20, with d the signed spare clearance in metres. Add another 28 times softplus(32 (0.14 − min d))/32 over that race. If there are no crossings, use 1 m for min d. Signed margin and termination outcomes come from the simulator after a race. Training uses clip(Δloss, −2, 2) and step sizes in learn.py. Save the initialization and steps 8, 16, 24 and 32.

## Score

The primary condition is 2 m/s peak gate speed and 1.6 s without camera observations. The primary score is gates passed, then number finished, then time. The fixed-speed breakdown uses 1, 1.5 and 2 m/s at 1.6 s. The gap breakdown uses 0, 1, 1.6 and 2 s at 2 m/s. Report all six conditions. Keep time comparisons on common finishes distinct from rates over all starts and T90, the 90th percentile treating failures as infinite. Use 5,000 crossed bootstrap replicates, aligned between methods and conditions. Resample five policy indices and 2,048 layout indices with replacement independently. Report marginal percentile intervals, seed-level sensitivity and the observed failure counts. With zero observed failures give a conditional bound per independent layout as in the parent study. Results are specific to the generator and trained policies. A tie on the primary score does not establish superior reliability.
