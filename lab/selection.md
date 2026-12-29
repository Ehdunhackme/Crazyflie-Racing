# Model choices before the confirmation races

## Signal balance

On the first actor batch of each round, the median of 0.14 × event norm / motion norm over five seeds and eight rounds was 0.01067. The norms refer to gradients with respect to the actor's trainable parameters, before clipping or optimizer scaling. This ratio does not describe either term's causal contribution to the final policy.

With policy seed 61 I tested a clipped weight equal to α ||g_motion|| / ||g_event|| (between 0.14 and 12), held constant for each round of seven updates. I used α = 0.3 and 0.7. With the planner and the default settings the three candidates each finished 510/512 development races at a 1.6 s gap. At a 2 s gap the default, 0.3 and 0.7 settings finished 507, 508 and 504. Only α = 0.3 went forward for a five-seed check.

I reran the 0.3 fit for policy seeds 62–66 and compared to the fixed 0.14 fit. The settings, step-zero feedback, GRU checkpoints, actor training layouts and validation conditions were paired. Three 128-course validation batches ran at 2 m/s and one at 1.5 m/s, all with 1.6 s gaps. The five original fits ran on a Windows CPU, the five additional fits on Linux CPU. Each policy is the best of eight rounds on a separate actor validation set.

| Weight | Gates / 20,480 | Finished / 2,560 | Mean time among finishes |
|---|---:|---:|---:|
| 0.14 | 20,449 | 2,553 | 7.7764 s |
| Clipped, α = 0.3 | 20,442 | 2,551 | 7.7565 s |

I kept the fixed weight. The faster variant dropped seven more gates. The numbers are for tuning, and either ranking may be noisy. See preview/gradient-screen.csv, weighted-0.3/flight-*/screen.csv and step zero in flight-*/selection.csv. The 0.7 variant was only fitted for the pilot. No result here uses the final layouts.

## Feedback

For each fitted controller I ranked steps 0, 6, 12 and 18 on validation. Each policy had 4,608 additional training starts for these settings. The final ranking includes the tilt and uncertainty adjustments, using the same four validation batches as the original ranking. I keep both rankings for audit. Step 0 means that the initial constants beat the search updates on the selection criterion.

## Two failure-driven checks

Step selection gave 2,558 finishes over 2,560 joint starts. On one failure the gate estimate put consecutive planes only 2.37 m apart. In 45,229 differences of neighboring gate labels on the training split the range was 3.1500–4.1499 m and the median was 3.6457 m. The second failure had a large vertical error despite a good last estimate. It required a climb and a turn with little time to spare. See residual-cases.csv and recovery.csv. Columns describing the true gate location were computed after the flight terminated.

I screened changes on the two affected 128-course development batches. I tested clamping an implausible spacing, braking on any predicted large miss, and a combination of both. A clamp alone reduced the shortfall on the depth case from 26.4 to 7.1 cm. General braking fixed both cases, but lost two other races and cost 0.10 s on average when I ran it on the full validation set. I also tried reducing forward demand only for an anticipated climb, with the inferred separation blended toward 3.65 m. See all screening measurements under preview/safety. They are tuning data.

I picked the simplest full fallback. For a stale reading at least 0.3 s old I check the separation from a nearby preceding gate (within 4.5 m of the aircraft, at least six sightings). If the estimate lies over 0.12 m outside the rounded training range 3.1–4.2 m I use 3.65 m for the projected plane. This is only a correction to planning inputs. I never replace a measurement in the GRU or look up an actual test layout. When the 1.4 s nominal rollout predicts a vertical shortfall above 0.32 m at an upcoming crossing, I reduce forward demand. This additional reduction fades for very near crossings and low speeds. The two checks produced 2,560 finishes and 20,480 gates, with 7.756 s mean finish time on the selection set. Perfect selection performance is not a test result.

The first comparison applied these same last two checks to PPO, motion and joint planners. I subsequently retired that panel. See revision.md for the updated controller and the new comparison. The scripts also test their earlier versions. All settings are now fixed. The confirmation ranking uses mean gates, followed by completions and then elapsed time. Report uncertainty for paired differences, even if it includes zero. The controller and forecast results are local adaptations and cannot be compared numerically to the 512-step score in DiffDreamer.
