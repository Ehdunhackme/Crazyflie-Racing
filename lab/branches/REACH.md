# How much room does the first turn leave for the second?

The extra verification sample from the first study changed my view of those clean finishes. On the 1,536 extra courses, five seeds and 1.6-second outage, the original joint planner failed eight times on five distinct layouts. Every one was a missed plane at gate six or later, after the camera outage had ended. This is descriptive. It cannot tell me whether the error began before the camera came back or how a slower approach would have ended. I did not screen any of the new settings on these courses.

I looked at [Penicka and Scaramuzza, §IV-B, point-mass trajectory search](https://arxiv.org/pdf/2202.03947) and [Teissing et al., §III-D, Eq. 15](https://arxiv.org/pdf/2409.16074). Velocity is shared between adjacent flight segments. A plan can reach either position in isolation while failing to make both with a single trajectory. They solve a trajectory problem with known geometry and choose intermediate velocities. I have two uncertain future centers, only estimated arrival times and no reference lap. I want to diagnose this effect in the residual pilot without adding any observations.

## Derivation for the proxy

Work on one transverse coordinate at a time. Let u be the H commands in the actor preview, e the two signed gate-minus-vehicle errors from that rollout and G the 2 × H response of the two transverse positions to normalized commands. Use the same 0.1 s zero-order hold, first order attitude lag and linear drag as in the existing correction. Freeze crossing times, forward commands, wind and gate estimates for this calculation. Replacing u with z leaves a residual e + Gu − Gz. I can ask for the smallest worst error across the **two** crossings

    d = min_{|z_j| ≤ a} ||e + Gu − Gz||∞ .

Here a is the chosen fraction of nominal authority. This problem has two rows even if there are many commands. Write b = e + Gu. The image of the command box is a zonotope. Its support in direction n is a ||Gᵀ n||₁ from [Correct-by-Construction Controller Synthesis for Safety-Critical Systems, Eq. 2.30](https://d-nb.info/1334171610/34). Adding the error square with half width d adds d ||n||₁ to that support. The smallest square reaching b thus has half width

    d = max(0, max_n (|nᵀ b| − a ||Gᵀ n||₁) / ||n||₁).

It is enough to test the two coordinate normals and the perpendicular to each nonzero column of G. In two dimensions the edges of this sum of line segments are parallel to a generating segment or a coordinate axis. This reduction also handles the one-crossing case by setting the absent row to zero. I check the construction against an independent minimax linear program, rank-deficient examples and the case where the two coordinates are individually attainable but incompatible.

This is exact for the two-row approximation only. The actual 3D controller couples thrust, attitude and forward speed. The drone can change its arrival times. Gate coordinates are estimated and can be wrong. A positive distance says it cannot center both planes under this fixed-time approximation. It can still pass them. Even a zero does not guarantee a successful flight.

## Pilot

Test on the same five development blocks as the earlier preview. Compare the longer horizon alone, braking from the two individual deficits, and braking from their joint deficit. Hold the actor, nominal trajectory computation, permitted observations, initial states, controller limits and score constant. Use the greater of lateral and vertical deficits with a = 0.88 and reserve some authority. Within the preview optimizer lower the cost of a command correction and reduce the progress reference when the deficiency is large and enough time remains. The nominal action always uses the original residual directly. Only a bounded correction can be added. No hard control limit is tightened in the simulator.

The three original validation profiles remain available to all seven actors. If this development comparison supports a new preview, add it to every family before freezing preview selection. No actor update, planner tuning or forecast fitting uses confirmation or preview-validation layouts.

### Independent solver check

The largest absolute difference between the geometric calculation and 120 linear programs solved using SciPy was 6.94 × 10⁻¹⁶ m. The explicit counterexample in `python -m branches.test_reach` has two individually achievable crossings and a joint deficiency of 0.8 m. This test checks the reduced problem with fixed crossing times only.
