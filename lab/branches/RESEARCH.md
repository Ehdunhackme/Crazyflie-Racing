# Getting the gradient from a near miss

After inspecting the original main test I could no longer describe the improvement as a win for the actor. Without online planning, the joint actor finished 2,292 races and BPTT 2,290 out of 2,560, behind PPO at 2,430 and the local residual DreamerV3 at 2,424. Distilling the planner into the joint actor got 2,512. All those scores are from the earlier experiment. I set aside another 2,048 independent layouts, shared with the follow-up in bounded/, to test any further changes.

## Reading and hypothesis

1. [DiffDreamer, equations 10 and 11](https://arxiv.org/html/2610.31617v1) separates the critic gradient from the path through the vehicle. In my initial adaptation a single critic saw the number of gates passed, a very weak signal once most flights finish. In ../fit.py the gradient for this term reaches the action via an imagined next state. Two approaches to a gate can predict exactly the same number of remaining gates, even if one command leaves much less margin for error.
2. [ABPT, §3.3, equations 9–14](https://arxiv.org/html/2501.14513v1) combines an action-value gradient at the start with a path gradient through a short rollout. This led me to ask about the *initial command* directly. Their learned action-value function and entropy objective are different from the paired simulation used here.
3. [Zeroth-order Deterministic Policy Gradient, Algorithm 1](https://arxiv.org/pdf/2006.07314) estimates action gradients by perturbing the small action vector rather than all the weights. I can restore the state and run two continuations with the same camera random numbers. That gives me a way to evaluate a command against its opposite at the exact same point in the race. I use a short fixed horizon, actuator clipping and paired directions. The assumptions guaranteeing an unbiased estimate of an infinite discounted value do not hold.
4. [Learning Visuomotor Quadrotor Flight Through Dynamic Narrow Gaps, Appendix on trajectory costs, equations 13–20](https://arxiv.org/html/2610.37557v1) separates near-plane centering from general progress and uses a smooth distance-dependent window. My rings have a circular clearance test and an actual crossing event. I can keep a smooth gradient for alignment and measure the event separately in MuJoCo. Their perception and task are different.
5. [Silver et al., §4.3](https://proceedings.mlr.press/v32/silver14.pdf) give conditions for a compatible critic. [Q-Prop, §3](https://arxiv.org/pdf/1611.02247) uses a critic as a control variate. A fitted gradient network has no automatic claim to either property. I keep the two rollout outcomes so I can inspect whether changing just the first command ever changes a gate event.
6. [AHAC, §4](https://arxiv.org/html/2405.17784v1) truncates gradients near stiff contacts. Our race ends at a failed crossing, without contact dynamics, so the problem is the hard score at the plane. A replayed binary outcome can change even if the infinitesimal derivative of that score is zero.

## Starting point

Use the same frozen observer, trained forecast-error decoder and compact policy already trained by DAgger. Compute a set of arrival features from the two visible gate tracks, vehicle motion and an estimate of bias from the *previous* action. A narrow MLP predicts a correction. Zeroing its last layer must reproduce the old actor. At inference this policy does no optimization and asks for no additional simulated state. The four rotor states and the pose are privileged simulator inputs, as in the original experiment.

The first 10 batches teach the correction to imitate the same full controller used in the parent DAgger run, on the new student's own visits. The label is recorded before executing the student. In training I give up to four times the weight to decisions in the 1.2 s before a plane crossing with very little spare clearance. The true clearance can only enter the loss after termination. I keep that checkpoint as a baseline for any claim about reinforcement learning.

## Checks before training

In fork.cpp I save each MuJoCo data structure and the surrounding race state, including camera history and random number generator. The controller's hidden state is held separately. In test_fork.py I restore the state after sending a different command and compare ten ticks of replay to the original binary. I do that nine times on two batches of 128. The vehicle state, sensor arrays, event records, gate clearances and one camera image per batch must be identical at every check. test_student.py also compares a whole flight for the untrained correction to its parent policy on the original and training binaries. The score-only runner uses the original binary.

## What a single command changed

In the first eight training batches, 33 of 9,719 interventions changed whether the simulated flight failed within 1.2 seconds. Before each update, I asked the local critic to predict the difference in cost for a new pair. Across batches two to eight its squared errors summed to 76.01. Predicting no change gave 69.59. Passing a test on a known synthetic slope does not imply a good model of the actual outcome.

In the second pilot I added the actual margin at each reached gate and the change in forward progress over 1.2 seconds. I also reduced the credit assigned to the learned gradient and strengthened the penalty on moving away from the starting policy. The new objective measures something different, so absolute errors cannot be compared across these two pilots. In 640 development flights, the compact actor finished 630. The additional imitation training got it to 638. After eight reinforcement learning rounds it still finished 638 and its average successful flight took 7.503 s instead of 7.600 s. It also lost six gates. One of the two misses moved from gate eight to gate two.

## Why I limited the climb

In that early miss, the forecast for gate two was within 5 cm of the actual center 0.59 s before crossing, scored at the true arrival time. The drone nevertheless arrived 1.13 m off center. The commanded climb and turn would have required up to 0.230 N on one motor, twice the simulator's limit. That number is a request at the decision instant. Actual thrust is always clipped. In both failed approaches I saw the tilt exceed the threshold used by the planner.

[Faessler, Falanga and Scaramuzza, Thrust Mixing, Saturation, and Body-Rate Control](https://rpg.ifi.uzh.ch/docs/RAL17_Faessler.pdf) and [Smeur et al., Prioritized Control Allocation](https://pure.tudelft.nl/ws/portalfiles/portal/29695506/51_imav2017_proceedings.pdf) motivate keeping authority for roll and pitch when collective demand is high. I use the same motor mixer as the parent controller to predict the largest increment above the mean motor force. I then reduce the request for vertical acceleration. I never change the plant or the lower-level controller. The analytic correction is a heuristic, without a hard guarantee of feasibility or a claim about real flight.

I tried the original one-step tilt check and five settings of this algebraic limit on the same development flights. All recovered both misses. The one-step check changed 12 of 48,330 commands. I picked the simplest setting that had the best mean time on both the imitation and fine-tuned pilots. It reserves 45% of the largest requested thrust increment and looks only at the current pose. The full results are in pilot/control-pulse-*.csv. These are development data, including the runs that motivated the change.

## Training pilot with the actuator correction

On the five pilot batches the same actor with the climb limit and a zero correction finished 639 of 640. Imitation finished 640 in 7.590 s on average. After four joint rounds the mean was 7.235 s with 640 finishes. After 12 rounds it lost a flight. These results are exploratory and reuse seed 62. In a matched screen on the first two batches, imitation and the four-step joint, path-only, cost-only and PPO pilots all finished 256 flights. Their respective times were 7.746, 7.368, 7.505, 7.611 and 7.776 s. I will keep the slower controls and test all scheduled checkpoints.

On this pilot the opposing command changed the failure flag only seven times in 18,864 pairs. Moving the clearance and progress terms into the query gave a much denser target. On rounds two through 16 the squared errors summed to 166.046 compared with 314.938 for a constant zero and 307.808 for the forward-only heuristic. Of the 12,413 pairs with a difference above 0.03 in absolute value, the sign was correct 11,246 times. A forward-only model got 10,790 right. These pairs are correlated. They tell me about the local cost in training, without demonstrating a performance improvement on unseen flights.

Pilot command differences from defaults in branches.train, all with --seeds 62

* --pilot basic --steps 8 --no-progress --strength 0 --drive .34 --anchor 4 --factor 1
* --pilot dense --steps 12 --strength 0 --drive .34 --anchor 6 --factor .48
* --pilot swift --steps 16
* --pilot control --steps 8 --modes path event
* Use branches.ppo --pilot policy --seeds 62 --steps 4 for the PPO pilot.

## Replay and timing check

The packed GRU evaluates only gates seen in a given tick. Ending the outage earlier in some lanes changes the row count of the matrix multiply. With all lanes on staggered schedules, the maximum absolute drift before a lane's own first reappearance was 1.812 times 10⁻⁵ across 5,424 shared ticks, including angular velocities. The first difference was at the scale of float32 rounding after another lane had already become visible. I also varied the future blackout end with every other row kept identical up to the first changed observation. The entire batches through those three prefixes (29, 39 and 49 ticks) were bitwise identical. See test_limits.py. The analytic cap matched independent bisection to 4.45 times 10⁻¹⁵ over 2,048 random cases. The directional derivative of the motion cost had 0.23% relative mean absolute error versus finite differences on 16 directions.
