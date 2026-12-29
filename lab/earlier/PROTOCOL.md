# Confirmation races

## What is held out

The earlier study in coupled used bases 2050000000, 2060000000, 2070000000, 2080000000. I saw those results and investigated why the corrected policy drove into the first gate. They are now development data, along with all historical tests including 328/768. The four confirmation batches have bases 1410000000, 1430000000, 1450000000 and 1470000000. Layout i uses base + 7211 i. I reserved these batches before fitting any final control policy. No feedback design, hyperparameter, or checkpoint selection may use confirmation performance. Report all named baselines. If I revisit policy design after seeing these races, retire this split and use fresh confirmation batches. The simulator definition stays fixed.

## Same races

Each race has eight moving gates and ends on the first miss, a state-limit violation, the eighth successful crossing or 20 s. Every controller is subject to the same output clipping, motor saturation and state limits. Vary wind, drag, thrust calibration, lag, initial state, gate positions, radii and phase by layout. Compute gate crossings at the interpolated plane intersection at the 200 Hz physics rate. The drone must clear the inside of the hoop with at least 0.10 m center-to-rim clearance. Subtract 0.10 m from the radius to get the allowed center offset. Apply a 12% independent frame dropout plus one forced camera outage. Start time is sampled deterministically from 1.8 to 4.4 s in 100 ms increments. Layouts, start states, gate motion and dropout draws are common to all methods. Images necessarily differ as paths diverge.

## Metrics

The primary comparison is **mean gates before termination, out of eight, at 2 m/s peak lateral gate speed with a 1.6 s camera blackout**. The other peak speeds are 1 and 1.5 m/s. The main blackout sweep uses 2 m/s and 0, 1.0, 1.6 and 2.0 s forced outages. Repeat the sweep on the original frequency distribution. Show finish rate, mean forward speed and time among finishers, paired time on common finishes and T90 (time by which 90% of all starts have finished, failures have infinite time). Report failure type and counts. Do not rank controllers by time among finishers alone.

Use five policy seeds 62 through 66. Observer initializations 162 through 166 correspond to them in order. If a fixed control law varies only through the observer, count those as observer runs, not five policy training runs. Compare a single fixed deterministic baseline once per layout. Preserve the pairing in all differences. Use 5,000 crossed percentile bootstrap replicates, resampling seed indices and layout indices separately and applying their Cartesian product to both controllers. These are marginal intervals. No claims of universal superiority or simultaneous familywise coverage. All results are for a local MuJoCo task. The paper uses a different vehicle, different gate sequence and 512-step score.

## Diagnostic examples

Use a different batch and fixed gate IDs for the two-second prediction figures. For forecasts compare the same targets from common prefixes. Sample the demo at the median successful flight time across all main-method trials under the primary condition. Select a second replay by the median shortfall among missed gates. Show the same course and policy seed at the other three speed settings.

## Training and selection

Observer. Generate 64 batches with non-overlapping course IDs. Separate lanes 112 through 127 of each batch for validation. Train with 512 prefixes per update using the fixed 8,000-step learning-rate schedule. For each training seed select the checkpoint with the lowest trajectory loss on these fixed validation tracks after up to nine detections. Use the same encoder, decoder, physical prior and loss for the 320- and 96-unit GRUs. Pad the smaller hidden state with zeros to preserve the control policy's size.

Control. Start from a frozen PPO policy and the same hand-coded initialization of the linear residual. Use the same training and validation course seeds as the earlier comparison. Eight collection rounds of 128 starts each. Select by standard time cost plus 0.35 times the 2 m/s time cost at base 416000000. A failure costs 22 s. The weights for this criterion were already fixed in the earlier study. Refit the MPC settings using the same 18 candidates on the first new observer. Each of the five controllers in a pairing sees the same GRU checkpoint, except when explicitly testing a different observer. The motion-only and value-only ablations remove one of the actor loss terms and retrain from initialization.

Feedback. The development pilot exposed a speed-reliability tradeoff. Repeat symmetric perturbations from a common parameter initialization, paired by layout, with the policy and estimator frozen. Compare on the same validation sets. Choose settings by gates first, finishes second and elapsed time on successes third. The validation set never contributes a policy update. Use separate logged counts for this extra interaction budget and the control training above. Training-level controls and inference-only interventions are distinct.

## Decisions from development

I separately checked how far the nominal dynamics drift with a fixed command tape, trained an input ablation of the observer and used a development-only policy seed for a gradient-weight pilot. The two error tests ask different questions and have separate layouts. The five observer fits always share a common set of input tracks and prefixes in each comparison.

I tested thresholds of 0.45 and 0.395 on predicted tilt, in units of sin(tilt/2). I retained 0.395. At a threshold crossing the action check first reduces upward demand, then allows two horizontal reductions. I also measured a 90th percentile transverse error on the observer validation tracks for each sighting count from 1 to 16 and prediction horizon from 0 to 3 s. I averaged the five tables for a single lookup. It sees no simulator labels at execution. I tried three strengths and thresholds on the same 512 development courses with policy 62. Of the two tied at 1.6 s I took the more reliable at 2.0 s, gain 0.52, threshold 0.30 m, weight 0.72 on the next gate. The lookup is added to the feedback controller at execution. Width and input interventions also use this fixed table.

The early feedback training objective did not include either execution check. I rank its four saved parameter sets (0, 6, 12, 18) again on the same 512 validation courses with both checks enabled. This is one new evaluation per candidate, not another update. All three feedback policies, including PPO and motion only, get the same trials, checks, and selection rule. Selected.npy always belongs to that actor. For the swaps in the supplementary table I use the full method's settings with a different actor or observer as a controlled intervention. I do not re-optimize a removed component.

Throughout this study "speed" on the horizontal axis is peak lateral gate speed. The drone's average forward speed is x at termination divided by that flight's duration, averaged over finishers. Flight time includes the final fractional control step and is resolved to 5 ms. A comparison of numbers within a paired interval that includes zero is inconclusive.
