# Using the steering that is left

## Why I looked at this

I froze this follow-up question after seeing the joint, shared PPO and shared BPTT results on the main courses in ../PROTOCOL.md. All of those courses, including the extra panels from the same experiment, are off limits for the new comparison. I keep the original study and its negative results. The same world model, actor checkpoints and MuJoCo dynamics stay frozen. I change the short planning step, using only data available to the controller. My objective is to improve the time to finish at high reliability, with priority for clearing gates and finishing.

The joint controller and PPO with the shared planner both passed all 20,480 gates. BPTT with that planner lost two gates but finished 30.4 ms faster on 2,559 common successes. The interval on the joint time minus BPTT time spans −33.8 to +95.6 ms under the crossed resampling. Steady advantages in time across gate speeds may just reflect the same five sets of weights. The clearest diagnostic was that the control reached its lateral limit for 20 of the last 24 commands across the four misses outside the main condition. The same gate and seed at the main condition reached the limit on four of those 24 commands.

## Reading before the follow-up

The last section of [the research log](../RESEARCH.md) describes the parts of [Tassa et al., Section III-C](https://www.roboti.us/lab/papers/TassaICRA14.pdf), [Qin et al., equations 5–7](https://arxiv.org/pdf/2309.06837) and [MPCC++, Section IV-A](https://arxiv.org/pdf/2403.17551) I checked. My solver uses a different parameterization from DDP. It has four geometric residuals, so I can solve for four dual coordinates and project whole command sequences onto their available ranges.

In [Learning Agile Quadrotor Flight in the Real World, equations 8–9](https://arxiv.org/pdf/2602.10111) predicted tracking quality affects trajectory speed. My gates move, so the effect of arriving earlier includes a change in the position of the gate. I keep this term in the local approximation. I use no map or reference trajectory. [Zhao et al., equations 7–8](https://www.dynsyslab.org/wp-content/papercite-data/pdf/zhao-iros25.pdf) reuse trajectories from successful laps for the terminal cost and constraint. I cannot rely on a previous lap on a randomly drawn course.

## Decisions for evaluation

First verify the bounded solve with an independent least-squares routine and compare simulated flights on development layouts. Give the joint, PPO and motion-only policies the same access to the planning changes, candidate budget, return function and newly drawn validation layouts. Keep a copy of the strongest previous controllers. Report if a change fails, or if the gain can be obtained by only tuning coefficients. Freeze the evaluation list, all checkpoint choices, scores, new layout generator and uncertainty procedure before opening new test results. Preserve every scored panel in the original study. This follow-up cannot turn an earlier comparison into an unseen result.

## How to refit the feedback coefficients

In the parent search, search.evaluate optimizes coefficients with neither the final tilt check nor a speed governor. The later validation enables both. The end-of-search vector is faster for some pilots, but I have no reason to think it is optimal in the presence of both checks. This motivates a new fit with the final action, through the entire race.

I checked [Choromanski et al., §3.1 and Definition 3.1](https://arxiv.org/pdf/1804.02395). I use independent blocks of 16 orthogonal directions (Gaussian QR, column signs corrected, independent chi lengths). One plus and one minus evaluation of each direction use exactly the same layout and external disturbances. All actor families use the same blocks within a seed. I clip the paired difference in loss at ±2 before an Adam-style update. The clipping and the noisy environment mean the unbiasedness or variance result for their estimator need not apply here. I keep every direction. Selecting only the highest-return directions as in [Mania et al., §3.3](https://arxiv.org/pdf/1803.07055) would also prefer easy layouts in this setup.

[Rajeswaran et al., EPOpt §3](https://arxiv.org/pdf/1610.01283) optimize the tail of return under uncertain model parameters. The event I care about is far too rare to estimate a useful gradient by counting misses in a single 128-race batch. I penalize both a sum over crossings and the worst clearance within the flight. This is a smooth proxy chosen here, with no CVaR estimate or safety claim. After each race the simulator provides the distance between the outside of the drone's 10 cm disk and the opening's edge at each plane. These labels are unavailable while choosing actions.
