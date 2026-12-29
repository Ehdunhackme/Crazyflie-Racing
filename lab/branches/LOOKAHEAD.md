# Can the learned actor leave itself enough steering?

At 2 m/s the new policy finishes much sooner in development. One of the four one-seed checkpoints still missed a gate after the climb correction. The important failure mode for decision making is running out of authority *one gate after* a hard turn. It is difficult to see in the first predicted step or a fit to a flight-level reward.

I went back to three works before building the diagnostic.

* [Pizarro Bejarano et al., Multi-Step Model Predictive Safety Filters, §V, equation 6](https://arxiv.org/pdf/2309.11453) measure deviation from a proposed policy over multiple steps. Their simulated input trajectory in §V-B suggests a simple interface to a black-box pilot. I have a policy I can roll forward and a learned model of moving gates, so I can use the upcoming actions without recording a reference lap. Their robust safety guarantee does not transfer to the approximate dynamics, soft gate objective or missing observations here.
* [Tearle et al., A Predictive Safety Filter for Learning-Based Racing Control, §III, equations 3–5](https://arxiv.org/pdf/2102.11907) track a reference input and limit abrupt changes. They also require a terminal set. A safe terminal set in a known static track is different from my online prediction with a moving opening beyond the field of view. My test measures how often the commands are changed, how much steering remains and the elapsed time, with no terminal certificate.
* [Bridging Performance and Generalization in Reinforcement Learning for Agile Flight, §3 and §4](https://arxiv.org/html/2606.27348v1) measures performance across unseen layouts and separates task diversity from learning progress. My split keeps drawing fresh independent layouts in parallel. I keep time on common finishes as well as the full distribution of success, since an average of inverse times alone can conceal changes in the number of misses. An actor has a feedforward residual. Memory belongs in the gate observer, where I explicitly measure forecasting accuracy.

The test here is whether *this same* single-pass actor can gain reliability when allowed to preview the effect of the next few commands, under the same per-axis limits, without losing the gains in flight time. Both the original actor and its lookahead variant remain separate results. The variants use the same previously unused confirmation cases as the new actor. The preview has no access to the simulator state used during training to evaluate a pair of actions.

## What I expect from the local approximation

In the first two development blocks, adding the 14-step correction with a 10 cm dead zone reduced crossings with less than 10 cm to spare from four to two. The mean time increased by 15 ms. Asking to center every crossing and slowing for bigger predicted errors lost two flights. A forward incentive on the same centered version recovered those two flights and improved time. I wanted to test which part of the approximation is likely to fail in a hard turn.

I read [Diehl et al., Real-Time Iterations for Nonlinear Optimal Feedback Control, equations 5 and 6 and §II](https://cdn.syscop.de/publications/Diehl2005c.pdf). I take a single regularized linear least-squares correction around a fresh policy trajectory. Their contraction result and their method of transferring an iterate between control steps are specific to that setting. I also looked at [Kong et al., iLQR for Piecewise-Smooth Hybrid Dynamical Systems, §III-C, equations 27–33](https://arxiv.org/pdf/2103.14584). The key issue here is the time of the event. Passing a gate changes the score and which target I pursue, without changing velocity at impact. The opening is not a contact constraint. I differentiate the interpolated miss at the predicted crossing for a *fixed* sequence of gate identities and fixed nominal commands. I make no smoothness assumption about the number of gates cleared.

For tick j let r₀ and r₁ be gate minus drone in metres at j and j + 1. Write D = r₀ₓ − r₁ₓ, f = r₀ₓ / D, e = (1 − f) r₀⊥ + f r₁⊥. For a perturbation δp of the vehicle positions and fixed gate motion, the negative change in e is

    −δe = (1 − f) δp₀⊥ + f δp₁⊥
          + (r₁⊥ − r₀⊥) ((1 − f) δp₀ₓ + f δp₁ₓ) / D.

This includes the motion of the gate over the shifted arrival time. The denominator is floored at 0.15 m in the local correction, and the crossing fraction uses a 0.01 m floor. I compare a fixed-lag translational model to a reverse sweep through the actual nominal transition Jacobians in rigid.cpp. Those Jacobians use centered finite differences before the box solve. Only the first corrected command is used in either case. I keep the estimated wind innovation fixed during differentiation and do not differentiate through the nominal policy, which supplies the initial sequence.

### Numerical check of the time term

I sampled 64 trajectories of 13 commands, two crossings per trajectory, and 12 directions in command space per trajectory. Four of the 12 perturbations affect only the longitudinal command. For this check I place the gate plane inside a step and prescribe the lateral and vertical gate motion, keeping the crossing in that same step. The central difference uses ±0.002 times the direction. I compute one relative L2 norm over all 3,072 predicted changes in crossing error.

The result on the local CPU was 0.0004504 with the arrival-time term and 0.35881 with that term set to zero. Both computations use the same local transition derivatives. This isolates an error in the linearization. It says nothing about the accuracy of the observer or the percentage of completed laps. Reproduce with `python -m branches.test_tangent`.
