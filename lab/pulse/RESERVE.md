# Can I still make the turn if I speed up?

The first pace pilot had seven failures when I tried to speed up whenever the next gate had just been detected. The learned rule had none. That alone tells me very little about the rare cases. There was just one example in its training data where changing the request flipped the failure indicator inside the short rollout.

In refit I measured whether the **nominal** plan allowed a steering correction after four more decisions. The proposal to change speed can invalidate that calculation. Here I check the timing of both gates after the proposed change. I haven't read the held-out results for the preceding three experiments.

## Which actions are common to both forecasts?

[Alsterda and Gerdes, Fig. 1](https://arxiv.org/pdf/2102.12045#page=1) use a first command shared by nominal and contingency horizons. [Xing et al., §4](https://arxiv.org/pdf/2605.22600#page=4) distinguish the shared prefix of several plans from actions that could change when new information arrives. [Lechardoy et al.](https://arxiv.org/pdf/2609.37612#page=1) discuss what breaks when uncertainties resolve at different times. I don't observe the return time of the camera. I compare two specific assumptions on the same forecast.

1. To allow a positive pulse, hold the lateral plan for four control intervals. Test if bounded steering **afterwards** would suffice for both targets.
2. To adjust steering, hold just the first proposed action. Change it if that would lower a penalty on the error still to be corrected. This is the one-step rule measured in ../steering/RESULT.md.

These are different decisions. A speed request can commit the drone to a crossing too early. A lateral change can put it in a position where a later correction will cost less. The two checks share a forecast, and can each be wrong. There is no contingency planner at inference that can see how the camera outage will end.

## The forward check

Work with the nominal actor rollout of length H = 17. For each future gate j and transverse axis let eⱼ be predicted gate minus vehicle position at crossing. Let sⱼ be the slope of that relative position versus forward distance. Approximate the response to one command by Gⱼᵢ in meters per normalized command unit. The displacement model and timing are in branches/lookahead.py and steering/filter.py.

Let d₀ be the change in current forward command from that nominal rollout, **including** the change by the earlier planner and all projections. Let c₀ be the corresponding transverse change. In the second tick consider both d₁ = 0 and d₁ = min(0.34, 1 − u₁), where u₁ is the nominal second forward command. On the second tick itself use only d₁ = 0 since the pulse ends. The new predicted offset is

    e′ⱼ = eⱼ − Gⱼ₀ c₀ − sⱼ(Gˣⱼ₀ d₀ + Gˣⱼ₁ d₁).

For each axis let B be the columns of G starting at the fifth tick. Hold the preceding commands as described above. Let b = e′ + B u, where u contains the remaining nominal transverse commands. For every offset δ inside the marginal error rectangle and either d₁, ask for a new command vector z with |z| ≤ 0.92 and

    maxⱼ |bⱼ + δⱼ − (B z)ⱼ| ≤ 0.36 m.

The maximum is over both gate planes. The correction must be a single sequence for the pair. It may differ across perturbations. Testing both endpoints for d₁ covers the connecting segment in this affine model because the attainable set is convex. It does not cover the additional changes of the feedback pilot at the second tick. I recompute the check at the next tick. I use the exact two-dimensional support calculation in refit/reserve.py. I drop a positive pulse if either axis fails the check or the first crossing is missing from the preview. I don't veto a negative pulse. If I drop the first tick I drop the second as well.

The 36 cm per-axis target and 92% input limit come from steering/QUESTION.md. A square with 36 cm half-width fits inside a disk of radius 59.5 cm, the smallest opening after the body allowance. That observation doesn't turn the 90th percentile into simultaneous coverage of both gates. Errors in the flight model, timing linearization and forecast can all invalidate the check. I don't change the aim point based on the actual trajectories in ../steering/middle.csv. That retrospective interpolation lost too much accuracy on ordinary approaches.

I check the forward calculation independently with a linear program, including zero authority and partially observed crossings. Validation includes pulses with neither extra check, each check separately and both together. I also keep the earlier independent choice for each actor without a pulse. No extra planning compute goes into the original baselines.
