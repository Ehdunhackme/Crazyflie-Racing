# Can the drone estimate a ring’s size while it flies?

On fresh pre-outage histories, the second gate had mean two-second 3D errors of 119.86 mm with the GRU and 118.16 mm after sharing other tracks. At time zero they were already 79.78 and 79.18 mm. Both models were frozen. This experiment began before the later race tests.

The camera assumes a radius of 75 cm. The simulator samples 69.5 to 80.5 cm once per gate. If the gate is smaller than assumed, the range looks too large at every sighting. An earlier trial passed two regressions of measured range against camera position into the residual network. Neither the mean arrival error nor the outlier count improved. Those statistics used smoothed measurements and ignored the transverse coordinates.

## Reading before implementation

* [Self-supervised Domain Adaptation for Visual 3D Pose Estimation of Nano-drone Racing Gates, Fig. 2](https://arxiv.org/pdf/2603.02936) relates estimates of one gate through relative camera motion. My drone gets the simulator pose, the gates move and only their longitudinal coordinate stays fixed.
* [Monocular-Inertial Multi-Gate State Estimation, pp. 9–10](https://arxiv.org/pdf/2612.19001) combines measurements with unequal confidence and handles late frames. I weight a detection using its estimated depth. My frames are synchronous.
* [O’Leary and Rust, equations 3–6](https://www.cs.umd.edu/~oleary/software/varpro.pdf) eliminate linear coefficients from a nonlinear least-squares problem. In this experiment eight coefficients are linear at a fixed angular frequency. I eliminate them from each damped local system to get one frequency update. The exact nonlinear variable-projection Jacobian would require additional terms.
* [BA-Net, §4.3](https://arxiv.org/pdf/1806.04807) unrolls a damped optimizer. [Yi et al., §III](https://arxiv.org/pdf/2105.08257) study the effect of a short optimization on learning. I initialize from the causal recurrent state. The first pilot uses a fixed numerical update and keeps the network weights unchanged.

## What is measured

The tracker predicts from its previous position and velocity, then moves 76% toward each accepted center. After more than five 100 ms ticks, it resets to the measurement. I invert this update using the two most recent detections. I approximate missing ego velocities by interpolation. The tracker uses a separate noisy velocity, so even the one-step inverse has some error.

Let d be the reconstructed relative center and e the camera position. Define b = (d_y,d_z)/d_x, the observed bearing slopes, and q = actual radius / 0.75. At time t relative to the last detection the predicted transverse center is

    p(t) = p(0) + c (cos(ωt) − 1) + a sin(ωt).

The residuals are X − e_x − q d_x and p(t) − e_yz − b (X − e_x). A bearing can contribute even when depth is noisy. Regularize toward the GRU estimate and the nominal radius. The prior and the measurements share data. This is a local correction with no claim of posterior calibration.

Use the earlier training and validation tracks only for this pilot. Check two-second accuracy, present error, large errors, short histories and independent gate motion. Keep the scheduled races intact. Any experiment on racing with the new decoder requires fresh layouts. A forecast improvement alone cannot show that the pilot flies better.
