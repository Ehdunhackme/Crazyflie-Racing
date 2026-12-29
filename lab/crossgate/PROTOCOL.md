# Forecasting one gate with the others

## Timing

This is a separate follow-up to the paired policy and preview. Their candidate lists, fits and the preview settings were already fixed when I developed the new observation model. None of the following changes a previous test. The first experiment is development history here. This document fixes the question and estimator training. Before opening the new flight data, record a second lock for the racing protocol, course lists, controllers and scoring scripts. No tuning on either experiment's held-out flights.

## Prior runs and choice

The short check used the first 16 data chunks and 120 updates. Then I compared two versions on training seed 62 for 1,800 updates each. The trial directory uses state and other tracks, the depth directory adds 14 channels from scale.py. For each I also trained an otherwise matched head without context. On 4,076 validation prefixes with peak lateral speed 2 m/s the first version reduced the number of two-second gate-plane errors at arrival over 59.5 cm from 198 to 116. Masking context at inference gave 142. Retraining without it gave 143. At the 1.6 second horizon the corresponding counts were 57, 30, 27 and 29. Prefixes on a track can repeat. These are development statistics.

The extra geometry passed an independent check on 640 least squares problems. It increased the two-second outlier count from 116 to 120, raised mean arrival error from 17.22 to 17.25 cm and produced a slightly worse validation loss. I will not use the geometry inputs in the formal model. I kept the source and results.

I also tried changing the last approach using one old checkpoint and one 128-flight development block. Baseline, readout, time objective and both finished 128 each. Mean times were 7.336, 7.330, 7.217 and 7.212 s. The speed change mostly came from optimizing time rather than perception. Keep these interventions distinct in the new test.

## Training

Use the original 52,397 training tracks with five stratified prefixes per track and 7,471 validation tracks with four fixed prefixes each. Train on 261,985 prefixes, select on 29,884. Every fit receives its own pretrained GRU, trained only on the earlier training split. The cached target hidden state uses half precision for storage and float32 for computation. Online inference uses float32. Keep every other state in full precision. Order by the actual detection time across observations within one layout. Never look up the speed setting inside the model.

The readout pools estimates of peak sideways speed, frequency, two swing radii and sighting count for the other seven slots. The two-output network produces a change in the estimated peak speed and a multiplier for the track weight. For n observations the unnormalized weight is

    1[n ≥ 5] clip((n−3)/11, 0, 1)² exp(1.2 tanh(logw)).

Normalize within the flight at the target's latest measurement. Include the weighted mean, disagreement and total weight as inputs. Append the target's own state variables, measurement correction and hidden state. The three hidden widths are 160, 128 and 96. Add a bounded residual to the 3D location, two transverse velocities, two transverse offsets and angular frequency. Use the same analytic harmonic transition through a gap. The decoder contains 89,682 learned parameters.

Train a pair per seed 62 through 66 from the same initialization and minibatch schedule. For shared, mask the other gates in a random 20% of examples. For isolated, mask them always. For the additional inference ablation use the shared checkpoint and clear the other-gate input without retraining. The five trained seeds align to the original five GRUs. No ensemble.

Use 3,600 AdamW updates of 288 examples, clipping gradient norm at 0.5. The learning rate ramps for 90 steps to roughly 0.0015 and decays with the cosine schedule in fit.py. Save the lowest validation objective checked every 300 steps. Use the eleven horizons in fit.GRID. For the transverse error measure the true center at the predicted horizon minus depth error divided by 3.8 m/s. This is an arrival-time proxy. Minimize

    E_h[0.65 ‖e_xyz‖² + 0.70 ‖e_arr‖² + 1.20 max(0, ‖e_arr‖ − .32)² + .020 ‖e_v‖²]
      + .42 ‖e_xyz(0)‖² + .012 ‖e_v(0)‖² + .001 (Δω)².

The .32 m threshold is smaller than the minimum 59.5 cm permitted error. The controller must also deal with steering and timing errors. The head does not use the true gate radius, crossing label or course ID. The original error-quantile network remains frozen. Its coverage under changed trajectories is unverified.

## Forecast check

Use the five held-out blocks called DIAGNOSTIC in layouts.py. For each seed collect the observation histories produced by the original one-pass paired policy with the original GRU. Keep the cut time and track indices identical for every predictor, selecting at the last decision before the forced blackout. Include separate conditions with a shared peak sideways speed of 2 m/s and independent gate motion using the simulator default. They share underlying layouts, with different dynamics. The independent case has a different speed distribution as well as losing the shared-speed condition.

For each of the two upcoming gates, count eligible tracks and compute Euclidean location error at 0, 0.5, 1, 1.6 and 2 seconds. The primary forecast contrast is the mean two-second 3D error on the second gate for shared versus original at 2 m/s. Secondary measurements include comparing against the identically sized isolated decoder, masking the fitted model, time-adjusted transverse error, misses of the smallest usable radius, performance for 1–5, 6–12 and 13+ sightings, and the independent-motion condition. Do not condition on surviving to the horizon. Record unobserved gates or prior failures. Give descriptive 95% intervals by independently resampling layouts and seeds, preserving all observation and method pairings. Estimating an error at arrival does not establish a change in race outcome.
