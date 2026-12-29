# Two estimates of the opening

I read [Learning Agile Gate Traversal via Analytical Optimal Policy Gradient, equations 14–16](https://arxiv.org/pdf/2508.21592) and [Learning Agile Flight Maneuvers, equations 8–9](https://arxiv.org/pdf/2209.11097). The first optimizes the margin to the gate with an inflated ellipsoid. The second interpolates four vertex crossings in the gate plane. Both helped me separate geometry and steering. Here I only model a circular cross-section at the plane and keep the same 10 cm clearance requirement for every trial.

## What can I aim at when the forecast is uncertain?

I have two estimates of the center. One is the oscillator prediction f, with an error radius r from the 97.5th percentile head. The other is b, the estimated middle of the swing. The generator limits the true motion to 0.53 m about the *true* middle. I take R = 0.53 m around b as an approximation. Both estimates can be wrong at the same time. In particular the network shares its inputs and hidden state with the predictor, and b can have a large error. The two radii have no joint coverage guarantee.

Suppose the true gate center z is inside both disks. I want the point that minimizes the largest possible miss over that overlap. For λ in [0, 1] and d = ‖f − b‖, expand the square about the weighted center.

    ‖z − [(1−λ) f + λ b]‖²
      = (1−λ) ‖z−f‖² + λ ‖z−b‖² − λ(1−λ)d²
      ≤ (1−λ) r² + λ R² − λ(1−λ)d².

The last line is a scalar quadratic. Its minimum is at λ = clip((d² + r² − R²) / (2d²), 0, 1). This is the construction in [Paquette and Vavasis, Lemmas 3.1 and 3.2](https://optimization-online.org/wp-content/uploads/2019/03/7127.pdf). I used a fact about disks in their convergence analysis. They did not study drones.

For interior λ the line normal to f − b through the new center intersects the two boundaries at a common pair of antipodes. That gives the matching lower bound on the enclosing radius. At an endpoint the same two perpendicular points on the smaller circle are still inside the other disk. For concentric disks I keep the smaller. For disjoint disks the derivation has no implication. I use the center of the smaller disk, with ties going to the forecast.

## Where the estimate enters

Keep the student and its predictions in the nominal rollout untouched. At each forecast crossing interpolate the offset f − b, the flight error and their per-metre changes in the crossing step. Choose r at the last sighting age plus predicted arrival time, using the arrival-error channel trained with a nominal 3.8 m/s. Subtract λ times the offset from the miss vector in the control solve. Subtract λ times its change per metre from the time correction too. The local approximation holds λ fixed. No information from a future image enters the decision. The original 90th percentile head still controls the progress adjustment.

## Checks before choosing preview settings

* Run `python -m branches.test_lens` on synthetic disks and an old pilot course. Compare the choice against a 4,001-point scalar search. Check the radius against the boundary and a matching lower bound. In the simulated pilot, recompute the shifts in both targets using the harmonic equation directly. Turning on the adjustment must leave the nominal commands and crossing times identical at the same starting observation.
* Run `python -m branches.lens_data` on the 7,471 original observer validation tracks with the same four prefix lengths used in fit_envelope.py. Short tracks can repeat a prefix. Record mean and upper tail error, count aims farther than 0.50 m or 0.595 m from the true gate center, and check both input disks. Use the original arrival-error convention. The 0.595 m threshold is the smallest nominal available radius. These counts are aim errors on existing tracks, not additional flight results. These data take no part in the final confidence intervals.
* Pilot the change with fast and with the common two-gate authority test. Use the same five development blocks and student as the original pilot. Report losses too. If there is evidence for a useful profile, give all seven eligible pilots the same additional option before opening the preview validation.
