# Learning a correction to the flight policy

## Question and chronology

Can the policy beat its own imitation checkpoint on a course it has never seen, with one forward pass per decision? Can we separate the contribution of a seven-step path gradient from the measured difference in outcomes after a single opposing action? I started this study after seeing the actor and planner scores on the earlier 512-layout test. All previous data, including earlier verification data, are development history here. See RESEARCH.md for the early trials and failures. The planner follow-up in ../bounded runs separately and shares only the unopened confirmation grid and frozen parent assets. All methods run in simulation.

## Data and compute

Use one PyTorch CPU thread per job. Rebuild the snapshot simulator with python -m branches.build. The standard simulator is the scoring binary. The training patch saves copies of MuJoCo data and the sensor and race state to roll out a pair from the same tick. No schedule, true gate center, crossing label, exact clearance, future observation or rollout branch is read by the deployed residual. It can use the simulator's pose, velocities, angular rates, rotor states, past command, crossing count and noisy gate detector, as can the original policies. The displayed motion runs at 200 Hz and policy commands at 10 Hz.

Use the disjoint sets in courses.py. Each base expands to 128 layout IDs, with a deterministic random start for the outage. All seeds and methods use the same layout IDs, speeds and starts. Individual gate observations also suffer a random **frame** loss of 12% when no outage is imposed. Development can use five PILOT blocks and training logs only. Never feed a selection or confirmation roll-out into a training update. Before selection, commit to the full candidate list in a second manifest. Before confirmation, commit to the choices, comparisons, grids and scoring code for both follow-ups. The primary score and uncertainty come from ../bounded/PROTOCOL.md.

* COLLECT blocks 0–9, one 128-race batch per step to train imitation.
* COLLECT blocks 10–25, one 128-race batch per round of adaptation. Rehearsals use these same training courses.
* PILOT, five blocks totalling 640 for open development. Some screens use the first two blocks.
* CHOOSE, six separate blocks of 128 for choosing checkpoints. Two blocks are at 2 m/s with a 1.6 s gap. Four cover a 2 s gap, no forced gap and the two slower speeds at 1.6 s.
* FINAL, 16 unrelated blocks of 128 on each of the six conditions in bounded.split. No course in these blocks may be used to choose a variant. Score each selected family on five policy seeds, 62 through 66, matched to observer seeds 162 through 166.

## Training

Start with the compact policy matched to each of the three teachers. Fit an additional MLP on that student's own states. One training step collects 128 races, labels them with the corresponding teacher's commands and makes 256 AdamW updates of 384 visits from the cumulative buffer. Increase the squared action loss weight smoothly from one to four for decisions up to 1.2 s before a crossing with low signed clearance. Prediction uses no clearance label. Keep each of these 15 checkpoints. The compact network, observer and error decoder are frozen.

At adaptation and scoring time use a common actuator correction. Find the maximum differential motor force d from the steering command and measured state. Compute c = max(0.65, 1 − 2(qx² + qy²)) and limit the normalized climb command from above by clip((4c(0.115 − 0.45d)/0.027 − 9.81)/6, −0.25, 1). All four true motor forces always clip in the simulator. This rule changes the actor's input to the low-level controller. It is a heuristic. Keep a separate no-correction intervention with identical weights.

Fit these arms independently on all five seeds.

| Parent | Update | Label |
| --- | --- | --- |
| Joint teacher | path and paired cost | joint |
| Joint teacher | path alone | path |
| Joint teacher | paired cost alone | event |
| Joint teacher | PPO | clip |
| Motion-only teacher | path alone | motion |
| PPO teacher | PPO | policy |

For path and paired arms, start from one nominal flight per course. Every eight ticks sample a different Gaussian direction in each active lane. Run two 1.2 s continuations from that state. Perturb only the first action by ±0.5 times the direction, project into the actual command range, then resume deterministic flight. Use the same episode history in both and in the original flight. Never train the scoring copy of the simulator.

For a branch, charge one for failure and sum 0.2 times the indicator of clearance below 0.15 m, clip(0.32 − clearance, 0, 0.45), and twice the squared shortfall below 0.55 m at each new plane. Fade only that last term linearly in the final quarter second. Subtract 0.38 times final x position in metres. Extend a successful finish to the end of the branch at 4 m/s. Difference the two costs. The slope net learns the difference given the actual projected action difference. Log predictions on each incoming batch **before** fitting that batch. Compare to zero difference and a fixed forward-acceleration heuristic. Exclude batch one from that pre-update comparison. The finite perturbation and clipping make this a local approximation.

Each round fits the slope net for 80 minibatches of 256 (120 in round one), using at most six recent rounds. The policy uses six minibatches of 128 drawn from the last two rounds. It differentiates a seven-step closed-loop cost with speed weight 0.55, centering at crossings, angular rates, excessive tilt, speed and changes in command. Its hard crossing mask has no derivative. Add the local cost slope times the departure from the recorded command. Match this second term to half the smooth gradient norm on the first minibatch, clamping the multiplier to [0.25, 18]. Keep a squared residual penalty of 3.6 relative to imitation. Drop one gradient at a time for path and event, retaining the same collection, critic steps, minibatch schedule and anchor. Both gradients are measured even when one is omitted.

PPO gets four stochastic visits with updates per course instead of a nominal visit plus two-way branches. This approximately matches executed decisions. Record actual counts. It uses the same residual, features, actuator mapping, anchor and course schedule. Log probabilities refer to the Gaussian before projection, with standard deviation 0.08. It receives the smooth per-step cost, true crossing and failure events and progress reward with no finite-window fade. Use γ = 0.99, GAE λ = 0.95, clip 0.2, up to four epochs of 512, stop an epoch sequence if KL exceeds 0.02. Policy and value learning rates start at 0.00005 and 0.0015. PPO and both path methods decay the policy learning rate by the same linear factor. The experiments match visits approximately and do not match floating-point operations. Separate the adaptation baseline from original end-to-end training.

Keep the same 4, 8, 12 and 16 step checkpoints in all six arms. Retain pilot results, including unsuccessful pilots. The detailed selection rule and any further development must be fixed before opening CHOOSE. No selection based on FINAL.
