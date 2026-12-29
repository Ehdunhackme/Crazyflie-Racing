# What the first test changed

On 27 December I locked the first planner, placed the hashes in earlier/frozen.json and raced it on the four batches listed in earlier/course.py. In the main condition it passed 20,473 out of 20,480 gates, one finish and four gates behind PPO with matched planning. It was 0.208 s faster on common finishes. At a 2 s blackout the difference was six finishes. I retired that set. It is useful for diagnosing errors. It cannot serve as the final comparison after those changes.

## Hypothesis

A camera track with three detections may be informative or almost useless. Counting detections cannot distinguish these cases. The observer already summarizes all detections. Predict a distribution of forecast error from that state and test whether I can trade a small amount of speed for fewer losses. The shared recurrent encoder, the point forecasts and the trained policy are frozen. No further in-flight observations are assumed during an imagined rollout.

I read the perception-aware planning, adaptive fine-tuning and occlusion papers summarized in RESEARCH.md. They motivated evaluating errors at the moving plane, preserving a reliable initialization and explicitly accounting for the timing error induced by poor depth estimates. This is an extension of the same factored model. It does not reuse a prior successful lap to identify a course.

The confidence decoder has two targets per 100 ms from 0 to 3 s. One is transverse error at a common time. For the other I approximate how much sooner or later the actual crossing occurs if the estimated gate depth is wrong. I use a nominal approach speed of 3.8 m/s. If the estimated gate plane lies Δx metres beyond the true one, I compare the prediction at horizon h to the true center at h − Δx / 3.8. I cannot observe the true Δx in a race. This is a training label. Pose error and a vehicle that changes speed are not accounted for in this approximation.

Three ordered quantiles at probabilities 0.5, 0.9 and 0.975 are fitted per target and horizon with the pinball loss. Each fit uses the corresponding frozen GRU. The split is unchanged. Draw one prefix from each of four equal parts of every training track, using the midpoint on validation tracks. A short track can contribute the same prefix twice. Train for 4,096 steps at batch size 512. Choose the lowest mean validation loss across all heads. A higher quantile is an estimate of error under the training distribution, not a guaranteed bound.

## Locks for the revision

- Use the previous development screens, training courses and retired first comparison only for development. Choose the final system on validation, before loading any of the next race results. Keep the earlier planner and every named controller as comparisons. Leave all pass criteria, action limits and success rules unchanged.
- Use five separately trained observers and actors with the existing seed pairing. The main speed and blackout comparisons use the four new batches at bases 1510000000, 1530000000, 1550000000 and 1570000000. Use 128 courses per batch and the same stride of 7,211. Report mean gates at 2 m/s and 1.6 s first. Use completions and then elapsed time to break ties.
- For a second reliability check reserve 12 additional batches at 1610000000 + 2000000 i for i in 0..11. Evaluate at 2 m/s with 1.6 and 2.0 s outages. Evaluate the original joint planner, planned PPO, planned BPTT and the revised controller on all these extra starts. Keep the 512-course comparison separate and use this larger batch to check the direction of small differences in the best controllers. Do not reselect on it.
- To check uncertainty calibration, reserve another four batches at 1644000000, 1646000000, 1648000000 and 1650000000. Use frozen histories independent of the training data. Compare with the count-only table at exactly matched prefixes. Report empirical coverage and pinball error instead of interpreting wider intervals as automatically better.
- A change in point prediction accuracy is not a claim about calibrated uncertainty. I keep the original two-second forecast comparison and its disjoint input ablation. The optional uncertainty component has no role in the plotted point estimates.
- The final archive includes both this note and the frozen dependencies from the previous round. If any setting is changed after the new test is examined, the new test must also be identified as development.

## Aiming at a moving ring

The two missed gates in the retired primary test had signed lateral errors of about −0.82 and +0.67 m in the forecast evaluated at the actual crossing, before the first new detection. In one case I got a new reading before the drone reached the plane, but too late for the airframe to move far enough. See dev-main.csv. In that file point_y and point_z give the drone's transverse offset from its earlier prediction at the time of crossing. They are computed after termination.

This led to a second idea. The largest lateral semi-axis is 0.53 m, the largest vertical semi-axis 0.33 m. The smallest permitted center offset is 0.695 − 0.10 = 0.595 m. If the center of the ellipse were known and the drone could hit it exactly, the gate would always enclose the drone, independent of phase. Neither assumption generally holds. The worst-case spare margin is only 0.065 m. This is a property of these courses. It does not extend to arbitrary gate trajectories.

Let b be the estimated center of the ellipse and q(h) the predicted location in its plane. I tested targeting b + (1 − α)(q(h) − b) when a track is stale and the forecast uncertain. I multiply both the displacement c and velocity v by 1 − α and subtract αc from the current position. That transforms every future prediction in the planner consistently. test_envelope.py checks this identity over the following 2 seconds. The adjustment applies to the planner's copy, including the actor's oscillator features. The GRU, actual measurement history and raw point estimates used in the forecast benchmark are unchanged.

This modification is my own response to the simulated ring geometry. It is separate from DiffDreamer's reward decomposition. No test layout, gate phase, future outage duration, true ring center or ground-truth radius enters a controller.

## Why steering changed too

I initially swept settings on six chosen development batches including two earlier misses, called screen in trial.py. Later I used eight validation batches (select) with five seeds each. There were 3,840 trials at 1.6 s and 1,280 at 2 s. The first planner lost 22 starts, all at 2 s. With the same braking gains, a learned radius and a maximum pull of 0.95, I lost 12. With more braking and a pull of up to 0.82 I lost 9. Replacing that version's learned radius with the old table reduced that to 7. The development screen was too small and unrepresentative to judge whether the new predictor was useful.

I replayed the failures and inspected the decision closest to 0.55 s before the miss. In six of the nine losses in the setting called steady, the point estimate at the actual crossing was within 5 cm in the gate plane. These six races also had a lateral demand over 95% of its limit at least once between 0.25 and 1.05 s before the missed gate. In the other three, the last sighting of the target was already 1.9 s old at the selected decision. Those were three observer seeds on one layout. The nine losses represent only four different layouts. See turns/ and inspect_turns.py. These diagnostic labels are only evaluated after a race.

A large lateral offset can be hard to correct if the current command already asks for nearly full acceleration toward the residual. In that case I tested briefly easing off the forward input. The direction matters. An earlier attempt to slow for any large error caused two new failures. The extra turn check keeps the larger of this reduction and the existing climb correction. It keeps the motion model, actor and bounded action space unchanged.

The small challenge sweep contains the entire batch that produced the above failures and a second batch from the original development screen at 2 s. I also reserved the four additional batches in expand for another validation check. Training, validation and tests have distinct roles. An improvement on a diagnostic course is insufficient evidence for a claim about new layouts.

## Asking for speed in the right places

The early policies could still request forward acceleration during an uncertain approach. Simply subtracting a small quantity from a large request left the drone accelerating toward a gate it had barely seen. I added an upper limit, interpolated with the original command as the error estimate increases. In the two diagnostic batches I could get through all 1,280 starts with the revised turn and speed checks, using either the learned estimate or the old table. These batches include known failures. Success here triggered a larger validation check.

I tested whether the time penalty of waiting for a better observation could be recovered in two places. With seven gates passed, there is no turn after the next crossing. Earlier in the race there may be stretches with two fresh, well aligned gates ahead. Each controller receives the number of gates passed. I varied the forward bias coefficient only as a function of that count, predicted error at arrival, age, speed and estimated bend. I kept the proposed bias fixed through the next 14-step rollout, then recomputed it with new data. The action limits and tilt check remain the same. This is a controller setting measured with validation races. It is separate from the trained reward terms.

## Selection rule

I choose among settings that completed both select and expand with the joint actor. Each must have the same 12 course batches with five seeds. First compare total gates and then finishes at 1.6 s, then gates and finishes at 2 s, finally average elapsed time among finishes across both. This gives the target duration priority when a slower strategy for a longer outage gives up a finish at 1.6 s. choose.py records the ordering and the complete list of eligible settings in chosen.json. I use those same constants with PPO and BPTT. These transfers also retain their own separately fitted feedback gains. I record their validation outcomes separately.

## A nonzero reference in the crossing correction

I tried increasing the bias everywhere on well-observed straights and again at the last gate. On select, line was fast among finishes (7.693 s) but lost 18 starts. ceiling finished all 5,120 with a mean time of 7.874 s. I next moved the preference into the optimization. At the predicted intersections in the nominal 1.4 s rollout let e be the 2D transverse residual, r the estimated error at arrival and a the age of the measurement. Each crossing gets a weight

    w = clip((slack - ||e|| - caution r) / 0.20) clip((0.30 - a) / 0.20).

Clip to [0,1] and set the weight to zero with fewer than three detections or no predicted intersection. Use the product for both gates on the course, or just the weight on the last gate after seven passes. Multiply by clip((5.7 - vx) / 1.15), a coefficient and exp(-0.54 j) for step j. This gives a preferred forward increment d0 in the normalized coordinates used by feedback.correct. All other entries are zero.

I minimize ||W^.5 (e - A d)||² + λ ||d - d0||². After writing d = d0 + z I can use the same solver on e - A d0. I keep the fitted scale on forward commands, cap, gains and checks. test_progress.py checks the exact solution against a direct least squares solve on 41 systems with zero, one or two active crossings, then checks the observation and margin conditions. Nothing is re-fit on a confirmation course.

## Additional geometry check

The center of the ellipse stays inside the ring on every course in the primary test. I reserved another 512 layouts at 1660000000, 1662000000, 1664000000 and 1666000000 to test what happens when this is no longer guaranteed. In a separate simulator build I scale both semi-axes by 1.6 and divide angular frequency by 1.6 so peak lateral speed stays 2 m/s. The comparison uses the same courses at unit scale. The initial state, base centers, phases, clearance and dropout schedule are shared. This intervention necessarily changes frequency as well as excursion. It is a distribution shift. None of the controllers is trained or selected on these races.

## Checking the tuning budget

A transfer with the same settings is a controlled way of changing the actor but gives the joint actor an advantage. I added an independent selection for the PPO and motion-only actors before any confirmation races. In addition to the three fully evaluated anchor variants (steady, dtable, middle), I included the two approach caps (ceiling and lookup) and five progress settings (window, race, edge, wide, rapid) with both error estimators. This is the same 15-element list for each of the three policies. The other development screens, including the earlier changes to actor bias, are preserved in sensitivity/. They are outside this decision grid.

Each actor gets 7,680 attempts per setting, from the same 12 batches of 128 lanes under five policy and observer seed pairs. This means 115,200 validation attempts per actor including the attempts already completed, with the same primary and tie-breaking rules as above. I retain both the common transfer comparison and the individually chosen controllers. When two settings are identical I reuse a single result. The joint actor had additional diagnostic runs during development. Equal validation budgets do not undo this design history.

The main prespecified result remains gates per start at 2 m/s and 1.6 s. The eight-gate ceiling can make several methods tie. In that case report ties, common-finish times, the T90 deadline and failures on the larger reserved panel. The confidence intervals describe a frozen comparison on the sampled course generator. They do not account for having tried different designs on previous courses.

## Recovery during a long blackout

I tried extending the outage to 4 s on a development batch (1140000000, seed 62). Without a fallback, 76 of 128 flights finished. During the gap there were 24 misses in 32 attempts at gates with no previous detection. There were three misses in 386 attempts with at least one. Another 25 flights failed after the camera came back. Waiting for an entirely unseen gate raised the total to 125 finishes. The other three misses had one, two and three detections, all over three seconds old.

I selected a separate recovery rule on development starts. The actor and observer are unchanged. See PROTOCOL.md, select_backup.py and backup-dev.csv. For each candidate I used five batches of 128 courses with one seed per batch at each gap length. The 1.6 and 2 s runs all finished. The 3.2 and 4 s results were 946/1280 without an intervention, 1251/1280 when braking only for unseen gates, and 1280/1280 for both versions that waited for a better observation on stale uncertain tracks as well. The latter two variants differed in forward speed and gains. The slower one took 8.5271 s per finish overall. The faster took 8.4702 s, so I selected it. I apply that same choice to each of the three validation-selected actors in the secondary test.

The selected version damps lateral and vertical velocity with gain 0.55 and moves toward the target with proportional gain 0.45 in normalized command units. It requests 0.5 m/s when the current gate is absent or at least 2.9 m away, reducing the set point linearly to zero by 1.9 m on weak tracks. It uses a forward velocity gain of 0.46 and horizontal command norm cap of 0.80. It cannot guarantee a stop. Waiting with no gate measurement has no escape if the camera never sees that gate again.
