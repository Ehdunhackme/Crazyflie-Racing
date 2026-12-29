# Matching the extra compute

All fits in SELECTION.md are fixed before preview selection. The single-pass policy uses one physics step to predict the velocity for the next tick. Here I allow the pilot to roll itself forward. I use the last two gate estimates, propagate without new observations, include an estimate of drift and keep the prospective commands within the same per-axis limits. The controller solves one regularized least-squares problem for the first two predicted crossing errors. Each step can change the horizontal and vertical commands by at most 0.38 times the corresponding gain, without ever expanding the original command limits. Only the first corrected command is executed. The climb limit and a one-step tilt check follow the solve. See LOOKAHEAD.md for the timing sensitivity and the approximations.

## Profiles

I use the same five options for each of the six selected residuals and the joint imitation control. In preview_grid.py these are frozen before using any new validation layout. The matched comparisons use the same exact observer and unlabeled controller inputs. The online analytic correction requires more compute and has no true-state gate oracle.

* fast uses a fourteen-step preview, no dead zone and an extra forward command of up to 0.12 before the solve.
* assist uses the same horizon and an uncertainty-adjusted dead zone up to 0.025 m. The extra command is capped at 0.07.
* local starts from fast and uses numerical one-step state and action derivatives for nominal crossings more than 0.22 m off center. The less expensive estimate uses exponential lags throughout.
* common extends fast to 17 steps. It computes how far a single command sequence would miss the two centers in a fixed-time approximation, using 88% of the available authority. That diagnostic can slow the approach and also reduce the regularization on a change to the command. See REACH.md.
* both uses common and changes only the solver's targets and slopes as in LENS.md. At each predicted plane I aim at the center of a disk enclosing the overlap of the two estimated openings.

Constants above are references in solver coordinates, before the final forward multiplier of 0.66 × 0.95. See track.py and lookahead.py for exact settings. The preview never changes the chosen residual, and the original policy still flies independently in the study. The development results are in pilot/preview-*.csv.

### How the pilot narrowed the list

I used the step-four seed 62 checkpoint and the earlier development courses only. The first two blocks have outages of 1.6 and 2 seconds with peak gate speed 2 m/s. The next three change those settings to (1, 1.6), (1.5, 1.6) and (2, 0). I kept fast, assist and local from the two-block comparison, including the one miss by assist. For the two extra choices I wanted a higher minimum clearance and a faster alternative to that setting. The single-pass CHOOSE candidates and rules were already locked. I recorded these separate preview options about a minute into that validation run, before I inspected its scores. I used the pilot logs only. This ordering matters because the earlier protocol called for all development before CHOOSE. The preview has its own later validation blocks, and all options were fixed before opening any of them. Clearance is a pilot diagnostic and does not enter the validation ranking.

| 5-block development pilot | Finishes / 640 | Mean on finishes (s) | Planes with <10 cm to spare¹ | Minimum (cm) |
|---|---:|---:|---:|---:|
| fast | 640 | 7.195 | 6 | 6.9 |
| 17 steps | 640 | 7.215 | 2 | 2.8 |
| 17, separate center tests | 640 | 7.234 | 1 | 1.4 |
| common | 640 | 7.238 | 0 | 10.1 |
| overlap only, 14 steps | 639 | 7.187 | 1 | −5.4 |
| both | 640 | 7.215 | 2 | 9.5 |

¹ Includes the plane missed by 5.4 cm. A fast time among survivors can hide a failure. On the original 7,471 observer validation tracks with four prefixes each and five fits, the change of target reduced the number of 2 s aim errors above 59.5 cm from 5,730 to 4,131 out of 149,420. Mean error went up from 18.43 to 20.07 cm. These are repeated observations of the same tracks. I retained the overlap rule only in the combined option, which finished the stress block here. All five settings are checked on fresh validation courses.

## Two independent decisions

The preview settings for each pilot compete on four blocks of 128 layouts, two at 2 m/s peak speed with a 1.6 s outage, one at 2 m/s with a 2 s outage, one at 1.5 m/s with a 1.6 s outage. There are five matched policy seeds. For each option this is 1,280 primary starts and 2,560 overall. The selection rule is the same as in SELECTION.md. All options, outcomes and selected constants stay in the archive.

A separate, final validation panel nominates a deployment for each actor lineage. Each gets the same four choices. Use the earlier planner with its independent tuning, the new single-pass adaptation, the new bounded planner or the selected adaptation with preview. Use six more blocks of 128, three at 2 m/s with a 1.6 s outage and one each at (2, 2), (2, 0) and (1, 1.6), where the units are m/s and s. Pool all five seeds. Use the same ranking rule for all three lineages, with 1,920 primary starts and 3,840 overall per option. No gradients or coefficient changes in this stage. A tie on gates and finishes in both strata goes to the fastest average time among successful primary flights, then overall, then lexicographic code.

All 12 alternatives and all seven preview variants, including the ones that lose here, also run on the common confirmation test. No validation flight is part of the final score. The joint lineage's nominee is the only one designated as main before the test. The roles named motion and policy are additional post-imitation updates of the motion-only and PPO lines. These are distinct from the unassisted BPTT and PPO policies.
