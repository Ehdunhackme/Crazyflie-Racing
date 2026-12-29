# Deciding what to take from the fit

The development observations carry four prefixes per validation track. The 29,884 predictions are repeated measurements, with all four prefixes available even for a two-frame track. The 4,076 prefixes in the 2 m/s subset came from 1,019 tracks. These are development results from fit 62. The pilot was conducted before any flight in the separate confirmation or shared-observer race panels. It used no scores from those panels.

| Estimator | Mean 3D at 2 s, all | Mean 3D at 2 s, 2 m/s | Arrival error at 2 s, 2 m/s | Arrival > 595 mm, 2 m/s |
| --- | ---: | ---: | ---: | ---: |
| Shared readout | 215.7 mm | 211.7 mm | 172.2 mm | 121 |
| Numerical fit | 217.7 mm | 206.0 mm | 162.6 mm | 163 |
| 25% correction | 212.3 mm | 205.9 mm | 166.6 mm | 125 |
| Correct depth only | 220.2 mm | 214.6 mm | 174.6 mm | 123 |
| Correct motion only | 213.1 mm | 203.0 mm | 162.1 mm | 166 |
| Use fit after 6 detections | 213.2 mm | 200.1 mm | 157.7 mm | 120 |

At 2 m/s the fit improved transverse predictions for 13 or more observations by 25 mm on average. With five or fewer it made those predictions 15 mm worse. Using its entire depth update cost another 8 mm in mean absolute depth error across the whole development split. The file validation-62.csv includes the subsamples, timing, errors at all horizons and unchanged GRU.

[Revach et al. §III](https://arxiv.org/pdf/2107.10043) use a learned gain driven in part by innovation and update differences. [Learned Uncertainty Calibration for Visual Inertial Localization](https://arxiv.org/pdf/2110.02136) shows why even the estimator’s own confidence features can be useful. My update learns a diagonal shrinkage in the decoded oscillator state. It sees the proposed change, goodness of fit before the first and second steps, the scalar curvature, history length, motion across the image and the plausibility of both ellipses. It predicts coefficients in [0,1] for depth, transverse position, oscillator velocity, phase offsets and frequency. If the two estimates agree it cannot invent a new state. The network leaves the GRU, the other-gate readout, and the numerical fit fixed. This is a regression problem. The weights are not probabilities.

## Decision for the next pilot

On seed 62 test whether a learned gain improves on both the shared estimates and the six-sighting rule. Test two-second mean position error, time-adjusted transverse error and counts of large errors. Check the independent-speed group as well. Downweight a gain in mean error if it pushes many more estimates over the smallest clearance. The holdout racing and forecast logs used in the other two studies remain unavailable for tuning this change. Make the choice to retain or discard it using validation and development only.
