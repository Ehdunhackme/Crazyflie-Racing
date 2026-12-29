# When to add forward speed

In the 640-flight development screen, a stronger time term in the last two gates saved 119 ms. Doubling its weight from 9 to 18 saved only a further 3.8 ms. Those flights used one checkpoint. Before changing any evaluation protocol I wanted to know how much more there was in the first six gates.

The [MPCC++ paper, section IV-A](https://arxiv.org/pdf/2403.17551) defines a corridor that gets narrower near a gate and closes the horizon with a feasible periodic reference. There is no such reference in these random, open-ended courses. My constraint has to follow a forecast. [Heiden et al., equation 20](https://eric-heiden.com/publication/2017-crm-to-iros/2017-crm-to-iros.pdf) reduce a reachability estimate by a term for map uncertainty. I use predicted errors at the crossing plane, without their map or perception objective. The earlier support calculation in [REACH.md](../branches/REACH.md) tells me if both centers are in range. I want to estimate how much extra forward input would still leave them in range.

## Reduced problem

Consider y or z separately. G has two rows, one per predicted crossing, and H columns, one per transverse command. For nominal pilot input u and residual e, put b = e + Gu. A unit increase in pace means a decaying forward pulse, with the first term at most .24 (normalized command). Use the local transverse-to-forward slope and the nominal lag model to predict a shift c of the two errors for this unit pulse. Advancing the crossing by dx / v_x changes the transverse residual by −c, so the two targets become b − αc. Let q be the positive 90th percentile from the frozen arrival head. Work with a fixed fraction of input authority a and an error tolerance d. For each α ask

    for every |δ| ≤ q, does some |z| ≤ a satisfy
    |b − αc + δ − Gz| ≤ d  ?

All absolute values here are componentwise. This is a diagnostic with recourse. It lets the controller change its entire transverse command sequence to match the realized deviation, which is optimistic if the observations arrive late. It is also conservative in allowing both gates to move adversarially in the error box. The quantiles are forecasts, not coordinatewise probability guarantees.

For n along a coordinate or perpendicular to any nonzero column of G, the condition is equivalent to

    |nᵀb − α nᵀc| ≤ a ‖Gᵀn‖₁ + d ‖n‖₁ − |n|ᵀq.

Use both signs. If α=0 is infeasible, apply no extra pace. Otherwise intersect the half intervals with [0,1]. Take the lesser of the y and z limits. The two-dimensional check is exact for the stated linear constraint because the supporting normals bound the image of the command box enlarged by the error square. Feasibility for the corners suffices by convexity. test_pace.py also solves for a distinct command sequence for each of the four corners using SciPy HiGHS, including rank-deficient cases.

Use this scalar to interpolate the speed target and forward reference for the existing box-constrained correction. The correction still balances progress with centering, respects the original multiplier, braking and command limits and applies only the first control. The normalized pulse is an approximation to that correction. This is neither a vehicle guarantee nor a terminal feasibility proof. Both gates must have been sighted and both planes must be in the rollout for the additional progress incentive. Switch it off once six gates have passed. Compare to the same incentive without the support check and the original pilot on development layouts. Keep the test data out of that decision.
