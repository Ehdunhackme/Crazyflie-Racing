# Reducing the forward request before committing to a turn

On the eight development batches picked for previous misses, a 75% increase in both early incentives moved the mean finisher time from 7.196 to 7.108 s. At the same time the pilot with the learned gain went from one to six misses in 1,024 starts. A four-command reaction delay used as a brake brought mean time back up to 7.201 s and still left six misses. A late adjustment on an already committed path is different from choosing the speed at which to enter it.

[Florence et al., §4.1](https://groups.csail.mit.edu/robotics-center/public_papers/Florence16.pdf#page=7) discuss carrying uncertainty through an open-loop candidate maneuver, without counting on a future measurement. My preview already runs without new detections. The extra speed request was independent of whether the last prediction left room for a typical error.

## Change

For both predicted crossings use the predicted displacement error norm plus the 90th percentile of transverse arrival error. Let M be the larger sum. Multiply the extra incentives by clip((0.30 − M) / 0.15, 0, 1). This only acts when both gates have been sighted, both crossings are predicted, and fewer than six gates have passed. At a margin usage of 15 cm or less retain the full extra request. At 30 cm or more restore the base speed target and acceleration incentive. Those thresholds are about a quarter and half of the smallest usable radius. The existing least squares adjustment, pose and motor checks and the last-two-gate term are unchanged.

This is a speed heuristic. The 90th percentile is a marginal prediction learned on different flights. Neither extrapolating it nor adding a nominal error gives a bound on actual miss probability.

## Last development screen

Compare a conditional brake at the original pace, an intermediate 25% extra incentive and the earlier 75% increase with the two-crossing check. Run the last two both with and without the conditional brake. First run those five on the same eight selected batches. Then include the unmodified learned update and rerun on all six ordinary development blocks at seed 62. Recompute the flight summaries for the unmodified setting as a regression test. Do not add the repeats to the sample size. All pilot configurations remain available in the four plan files. The first two predate the extra margin check, which defaults to off.

To avoid choosing solely from an unusual group of layouts, include the simplest learned update in the final validation menu even if it loses on these pilots. Leave both the selection and the test draws untouched until their own manifests are ready.
