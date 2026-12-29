# How late can a steering correction start?

In the joint controller’s validation data I found misses at gates 5, 6 and 7, including several with a 2 s outage. A small mean forecast error would be compatible with all of them. Before intervening I set up a replay of every failed validation batch from the preceding observer. `near.py` checks all aggregate scores against that run. It then puts the gate center predicted at each decision next to the true center at the time the vehicle actually reached that plane. That last time comes from the simulator after the flight. It is never a control input.

## Sources and differences

* [SkyDreamer, reward design](https://arxiv.org/html/2510.14783v1) scores virtual gates on both sides of the nominal plane to allow for thickness. I have one plane per gate and a 10 cm radius deduction. A narrow pass in this test says little about the room for a tilted body or the motion after passing the plane.
* [MonoRace, Reward Function](https://arxiv.org/html/2601.15222v1) uses a ceiling on progress per step and a separate penalty for off-center passes. That gives a speed and precision tradeoff. I want to change speed online because the amount of recent evidence varies across gates. My policy commands tilt and vertical acceleration at 10 Hz. It cannot issue independent motor commands.
* [Falanga et al., Section II-B, Eq. 3–5](https://rpg.ifi.uzh.ch/docs/RAL19_Falanga.pdf#page=3) compare time to contact to the time needed for a transverse maneuver. Latency reduces time available to turn. Their example has constant forward speed, a bounded lateral acceleration and a stop in lateral motion. My remaining distance is uncertain, the speed changes, and the state at the first gate must also admit a turn to the second.
* [Alsterda and Gerdes, Fig. 1](https://arxiv.org/pdf/2102.12045) constrain the first action in a contingency plan to coincide with the nominal action. I can test the effect of any assumed observation delay by fixing a whole prefix of the existing preview. I only measure the remaining steering authority. I don’t optimize separate plans in a scenario tree.

## A delayed observation

The previous [pace calculation](../crossgate/PACE.md) lets every hypothetical gate offset change the very first steering command. An estimate can stay wrong through a blackout. What if the first several commands have already gone out before I see the error?

On one transverse axis let G be the 2 by H local steering matrix, e the vector of two target errors, and u the nominal sequence. Hold commands 0 through k−1 at their nominal values. Write B = G[:,k:] and b = e + B u[k:]. After that time a new measurement shifts the predicted centers by d, with |dᵢ| ≤ qᵢ. Under this approximation the required tolerance ρ is the smallest radius for which

    for every d, some v with ||v||∞ ≤ a satisfies ||b + d − Bv||∞ ≤ ρ.

The image of the command box is a polygon. Adding an error square gives edges parallel to the coordinate axes and to the columns of B. Thus it suffices to check the signed edge normals n. With ||n||₁ = 1, the smallest nonnegative ρ is

    max(0, max_n |nᵀb| + |n|ᵀq − a ||nᵀB||₁).

Test the two axes and every nonzero column’s perpendicular. This is exact for this linear problem. If q comes from two marginal forecast quantiles, it does not describe simultaneous coverage. The two transverse axes interact through attitude and motor saturation, and actual arrival time changes with the maneuver. The delay k is a controller setting. It is never read from the scheduled camera outage. Use a held-out development screen before considering the intervention for a new race test.

## What happened on the earlier validation set

I replayed all 17 batches with missed gates, across the five pace settings for the joint policy in crossgate/validation.csv. Each replay had to reproduce the original number of decisions, gates, finishes, times, clearance summaries and failure counts. The 19 misses represent only seven different courses.

I took the 100 ms decision nearest to 650 ms before the missed plane. In 16 cases the miss was before the camera returned or within half a second of its return. On those five courses the gate estimate at the crossing was wrong by over 50 cm in all 16 cases. Median error was 71.7 cm. The other three misses came later. They had a median forecast error of 1.9 cm at the same lead time.

I asked whether the tolerance estimate ever exceeded 30 cm between 1.1 and 0.5 s before each miss, including those endpoints. It did in two cases with immediate correction and 17 with a four-tick delay. I chose this threshold and window after looking at the replays. This is a description of failures. It gives no false-alarm rate. Successful crossings in the same batches provide one check. Compare immediate and delayed controls separately in flight. Even a perfect flag would not imply a maneuver is feasible.

## First control test

Use the same one-step actor and 17-step preview, with the learned readout. During the first six gates increase the progress incentive only when both gates are predicted in the horizon. When ρ rises, start reducing longitudinal tilt around 24 cm and reach full correction by 44 cm. Use the velocity estimate from the vehicle and the ages from its tracks to set a lower reference while the gate has gone unobserved. Never read an outage flag. Recheck the command and the motor limits. Test 0, 400 and 600 ms of assumed delay. Early in the pilot compare an increase in speed without this reserve, the reserve at the old pace and both together. Keep the frozen data and original scores intact.

Compare all changes against the unaltered requests in controlled runs. If the reserve helps, include the immediate-correction alternative and a no-change variant in the next race study, and let the PPO and BPTT lines use the same options and the same estimation code.
