# Can I still correct the turn after the next command?

In the fitting study the joint pilot that guarded its speed finished every start in the main validation condition. It lost three starts at the lower peak gate speed of 1.5 m/s, two on the same layout. About 700 ms before reaching gate five the vehicle was moving at over 3 m/s sideways. When its gate estimate improved it used nearly all its lateral input. At gate eight on another layout the estimate was already close. The vehicle had been moving forward at 6.25 m/s. Slowing down alone may not fix the way it enters the turn.

This development note was written during selection for the other actors. No final scores from the three ongoing studies have been examined. I keep those registrations, checkpoints and comparators unchanged.

## Prior work

- [Wabersich & Zeilinger, §III](https://arxiv.org/pdf/1812.05506#page=4) search for a recovery plan starting from the state a learned action would leave behind. My previous diagnostic started with the nominal rollout and only clipped forward demand. It did not put the proposed first command back into the reachability test.
- [Predictive control barrier functions, Fig. 3](https://arxiv.org/pdf/2105.10241#page=4) illustrate why optimizing slack once does not ensure that it gets better on the next step. I report loss of predicted feasibility explicitly.
- [Singletary et al., §III](https://arxiv.org/pdf/2201.04331#page=3) filter commands for racing drone geofencing with an implicit barrier using a backup trajectory. Their boundary, dynamics and guarantee don't carry over to a moving opening or uncertain observations.
- [Romero, Penicka & Scaramuzza](https://arxiv.org/pdf/2203.09839#page=2) replan for changing conditions. [Qin et al.](https://arxiv.org/pdf/2309.06837#page=3) treat the timing of waypoint visits as a planning variable. I use the local timing derivative in the earlier preview, without optimizing the whole path.

## Geometry

Work along one transverse axis. For the predicted pair of gate times, e is the nominal two-vector of gate position minus drone position. Let G be the 2×H displacement response to normalized transverse commands u. The lag and drag are those used in refit/reserve.py. Let a be the proposed new first command on this axis, a₀ the actor and planner output after actuator checks, f the proposed forward command and f₀ the first forward command in the original rollout. The interval for correcting future commands starts at k≥1. I hold the original transverse commands fixed at indices 1 through k−1. Put B=G[:,k:]. The two offsets left to steer are

    b(a) = e + G[:,0](u[0] − a) + B u[k:] + C(f₀ − f).

C is the local derivative of crossing error with respect to increased forward displacement times its response to the forward command. A drone that reaches a gate early sees its relative center at an earlier time. Because e is gate minus drone, the increase in forward input *reduces* e by C times the change. For a disturbance box q, remaining inputs of magnitude at most c, and a tolerated error d, the condition is

    for every |δ|≤q there exists |z|≤c with |b(a)+δ−Bz|≤d.

As in refit/reserve.py, the two coordinate axes and vectors perpendicular to nonzero columns of B suffice. Normalize each n to unit 1-norm. Take both signs. The worst violation is

    r(a) = max(0, max_n {nᵀb(a) + |n|ᵀq − c||Bᵀn||₁ − d}).

Take the nearest command with a quadratic penalty on excess error,

    min  r(a)² + λ(a − a₀)²,    −1 ≤ a ≤ 1.

I use bisection on a subgradient. The objective is strongly convex. The zero line handles feasible commands and a command already in the feasible interval is unchanged. I check the value independently by enumerating all line intersections and stationary points, including bounds. A separate implementation checks the residual against the four disturbed corner problems by linear programming. I also reapply the original actuator checks. I do not treat the per-axis box or the gate forecast as a flight guarantee. The linearized error, the independent treatment of the axes and the timing derivative all break down during large changes. The test can miss an entire gate if the gate never enters the horizon.

## First development run

This is a steering correction for the same world model. No new learned weights. Use the four-step delay, 92% of nominal future authority, d=0.36 m and λ=0.008 m² per squared command unit. Use the model’s 90th percentile of the transverse error in both directions. Match a one-step delay so I can tell what the extra reaction time changes. Rerun actuator checks and reject changes that increase the penalty under the final proposed command. Start from the same joint actor and the validation-selected speed setting in refit. Compare on every block containing an earlier validation miss for this setting, plus the six ordinary development blocks of the numerical study at seed 62. Each replay retains all 128 lanes. Check for exact baseline reproduction. These are development examples chosen after the fact, not independent evidence. A change is worth a new study only if it recovers a miss without introducing a new one on the earlier challenge and does not reduce total gates on the ordinary blocks. Time on common finishes and how many steering commands the filter actually changes both matter.
