# Racing through a camera blackout

This folder contains the local MuJoCo experiment behind Dun Li Chan’s Crazyflie article. It includes the frozen controllers, training histories, per-race rows, trajectories and figure data. No part of this code connects to an aircraft. The flight model, state estimates, masks and gates are simulated.

I used [DiffDreamer](https://arxiv.org/html/2610.31617v1) for the separation between explicit flight dynamics and learned scene dynamics. I adapted the observation model, the command interface, the objective and the evaluation. I did not import its benchmark scores. See [RESEARCH.md](RESEARCH.md) for the papers behind the design, [PROTOCOL.md](PROTOCOL.md) for the holdout and scoring rules, [selection.md](selection.md) for choices during development and [revision.md](revision.md) for the change after my first test.

## What to download

- Extract `experiments.zip` for the code, raw races, selected settings and replay data. Run `python audit_races.py` in the extracted directory to recount the results. This needs Python 3.11 or newer and no third-party packages.
- To run the simulations or verify the frozen model hashes, extract `policies.zip` into the same directory. It supplies the saved PyTorch and JAX parameters. The archive has its own WEIGHT-SHA256SUMS.
- To retrain the gate model, also extract `training-tracks.zip`. Those observations are separate so a race audit does not need to download the training set.

## Check the numbers without a GPU

The remaining checks use experiments.zip and policies.zip together. Run commands from the extracted directory. Keep one unmodified extraction for the checksums and use a second working copy for new runs. Python 3.11 with NumPy is sufficient for the first checks. Hash verification covers the original bytes, including line endings.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install numpy==1.26.4
python reproduce.py check
python compare.py dreamer ppo motion mpc firstplan awareppo awaremotion tunedppo tunedmotion
python rebuild_results.py
```

The check command verifies SHA256SUMS, course pairing, split IDs, row counts, run selection, cross-platform checks and the example selected for the video. The verification and calibration CSVs are checked independently. The original frozen summary entry point tried to index an outage dictionary as an array. Use `rebuild_results.py` for the summary. It checks that the only change to the additional-panel calculation is the selection of the requested outage array. The race code, stored rows, comparison variables and resampling process are unchanged. The separate freeze manifest hashes the controller dependencies before racing. Recomputing the summary rewrites audit.json, results.json and examples.json. Small changes in floating point output are possible across NumPy versions.

One figure check in the standalone validator still had the old axis limits. I corrected that check to use the Figure 2A viewport, x from −6 to 8 m and y from −3 to 3.5 m. A separate browser test checks the plotted lines. No observations or scores changed.

- `audit.json` contains every condition, including the original lower speeds, with per-seed means, failure counts, paired contrasts and uncertainty.
- `results.json` contains the tables for the article. `examples.json` contains the plotted coordinates, distributions and replay IDs. `run-record.json` records hardware, parameter counts and durations. I measure elapsed time separately for training, validation and the evaluation jobs. CPU batches ran concurrently. `log_runtime.py` checks and totals the completed jobs. The first column in each Dreamer evaluation file is the seed, the second is elapsed nanoseconds and the last is the peak sampled GPU memory in MiB.
- `scores/{method}-{seed}.csv` and `dreamer-{seed}/scores.csv` contain one result per attempt. The key is (seed, course, speed, gap). Speed is peak lateral gate speed in m/s, with 0 denoting the original distribution of angular frequencies. Gap and start are in 100 ms ticks. Time is in seconds. Position x and miss_margin are in metres. The margin is signed and negative for a miss.
- `audit.json` → `revision.actorTest` compares the joint policy with the other actors, alone and with the planner frozen. See actor_test.py for the paired four-way contrasts and the results omitting one seed at a time.
- `precut/forecast-*.csv` contains the two forecasts per primary flight just before its own blackout. Run `python flight_error.py --run` after regenerating the joint controller's scores and `python flight_error.py` for a summary. These replays must agree with the same original race log. They are not new starts.
- `race-results.csv` has one row per method and condition for the main, extra, swing and long blackout panels. I included repeated 1.6 and 2 s starts for new interventions only. A paired interval always subtracts the row controller from the joint controller at that speed and gap. The fixed original PPO has one run per layout. Each of its flights pairs with all five trials from the joint policy.
- Result 1 is a finish, 2 a state-limit violation, 3 a missed aperture and 4 a timeout. Log files prefixed `crossings-` contain attempts for the primary condition, including misses. The usable radius is the hoop radius minus 0.10 m.
- In the main comparison each controller runs 512 layouts crossed with five seeds. A shared layout controls the initial conditions, dynamics variation and dropped frames. The current images depend on the actions. A deterministic original PPO policy runs once per course. MPC varies the observer seed only. Repeated results on a layout are dependent.
- The primary outcome is gates cleared out of eight at 2 m/s with a forced 1.6 s blackout. Other durations, speeds and larger gate swings are secondary. `report.py` computes paired differences with 5,000 independent resamples of layout indices crossed with resampled seed indices. T90 counts a loss as infinite time. Paired mean time uses only runs both controllers finished. These answer different questions.

- `verification/` gives a second, larger comparison on 1,536 different courses with two blackout durations. `coverage.csv` uses 512 other course starts to ask how often a forecast falls inside its estimated error radius. Only histories available at the snapshot enter that analysis.
- `earlier/` retains the initial nine-method test before the confidence head and new control changes. Its hash list uses files from that folder when available and otherwise the unchanged file in this directory. I retired those courses when I used their two misses to diagnose the initial controller. `earlier_results.py` verifies the hashes and regenerates its figures of merit.
- `sensitivity/` and `turns/` are development data. The former contains per-batch summaries for each setting, the latter contains post-flight errors for selected failed runs. `python screen_report.py` reports the number of lost gates and starts.

- `excursions/` compares normal and 1.6× gate swings at fixed peak lateral speed on 512 more courses. `excursions/motion.csv` records the center, amplitudes, usable radius and angular frequency of every gate at both scales. The controller never gets this file.
- `rare_events.py` reports a one-sided exact binomial upper limit on the probability that at least one of the fixed policies fails on a new course. The effective sample size here is the number of layouts, not the number of starts. A discrete bootstrap can return [0,0] when all outcomes match.
- `planning_cost.py` counts validation runs and sums elapsed times from the batch logs. The primary grid, diagnostic trials, CPU search budgets and A100 fits are accounted for separately.

## Run a race

For one new course, download `fly.zip` or run `python race_kit.py` from the extracted experiment with the policies installed. Follow FLY.md. The kit includes just the simulator, five sets of joint weights and the offline viewer. The runner uses a separate range of layout IDs and leaves the test logs alone.

Use a Linux x86-64 machine with g++ and OpenMP. The confirmation suite used CPU PyTorch 2.6.0, NumPy 1.26.4 and MuJoCo 3.3.7. A separate Windows development environment is listed in requirements.txt. On Windows use MinGW g++, set RACE_DLL to an absolute .dll path and activate the virtual environment from Scripts.

```sh
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install mujoco==3.3.7
export RACE_DLL="$PWD/race.so"
export OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python reproduce.py build
python smoke_controller.py
python count_weights.py
python test_camera.py
python test_progress.py
python test_reserve.py
python test_apprentice.py
```

The camera test runs two identical command tapes with and without a gap on 128 development layouts. It verifies that the pixels outside the gap and the vehicle states agree exactly. All 2,048 masked images must be blank. Replacing the stale camera coordinates and velocities with arbitrary values must give exactly the same gate state as autonomous prediction. This uses the observer weights.

The build checks nominal free flight against MuJoCo for 14 commands, the sign of roll in both directions and the derivative of a multi-step rollout. `smoke_controller.py` checks bounded actions, matched observation prefixes and the frozen-center intervention. `check_platform.py sample.npz linux.npz` compares the initial scene and the response to a fixed action tape. The supplied linux.npz and local.npz are the original checks on Linux and Windows.

Finished race files are skipped. In a new working copy, move the original scores aside once before rerunning a method.

```sh
mv scores scores-supplied
python reproduce.py race --methods refined --seeds 62
python reproduce.py race
mv verification verification-supplied
mv excursions excursions-supplied
mv blackout blackout-supplied
python reproduce.py extra
```

The first race command runs a single checkpoint over all ten conditions. The race command without filters runs every CPU method, including the earlier checkpoints. Run each role in its own process as in reproduce.py. The earlier models use their original feature code in small, legacy and previous. The full CPU comparison takes substantially longer than replaying one flight. The extra command runs the additional reliability races, the uncertainty check, the paired gate excursions and the long-blackout panel. It builds a second library with a gate amplitude multiplier. At unit scale a separate test compares observations and a control tape to the main simulator. The DreamerV3 scores already present under dreamer-*/ are used when summarizing unless you rerun that agent separately.

## Replaying the misses

After the main runs I inspected every joint-controller miss in the six conditions with a specified peak speed. I replayed the same gate on the same seed and course at 2 m/s with a 1.6 s outage. Two of the comparisons change speed and two change the outage. I selected these cases by outcome, so comparisons of their trajectories are descriptive. They cannot tell me whether removing a frame improves racing on average.

- Run `python review_misses.py` to check the paired recordings in miss-review.json without a simulator. Forward velocity is sampled at the closest 5 ms step and clearance at the interpolated plane crossing. A positive margin means the drone passed with room left over after the 10 cm allowance.
- Run `python review_misses.py --replay` in a separate working copy after evaluating the joint controller to regenerate those traces. I stored the recent commands, raw forecasts, corrected targets, tracking errors and time since the last sighting. Predictions are evaluated at the eventual crossing time after the race. The 500 ms inspection uses the last decision at least 500 ms before the crossing.

## What runs at a decision

The 27 g model advances in 20 steps of 5 ms per action. The initial vehicle is already airborne. There is no contact simulation at the gate. I score the interpolated intersection of the center of mass and the moving aperture. The first miss ends the race. `camera.h` rasterizes eight distinguishable rings at 112 × 84. It recovers centers from ray directions, attitude and a nominal radius. `fleet.py` exposes the simulation to the controllers.

The observer gets those fits and the vehicle state. It predicts the center of each gate from a 320-unit recurrent state with an elliptical motion prior. At inference the drone also gets the simulated pose, velocities, motor state, last command and number of gates passed. The policy never receives the true gate phase, speed, radius, upcoming blackout time, wind or thrust variation. The forced blackout removes the masks only. I supply true gate trajectories for supervised training and use actual pass events and margins to train or tune the controller. The earlier PPO initialization also benefited from training with privileged gate positions.

- `world.py` processes detections and advances the gate states. `pilot.py` builds 680 features for the next two gates. `rigid.cpp` advances the nominal vehicle and computes centered differences for the backward pass.
- `confidence_model.py` estimates ordered quantiles of transverse error at 31 different horizons. `arrival.py` estimates error either from that network or from a 16 by 31 table indexed by detection count and horizon. The latter won validation. It changes the target and the forward speed. The estimated gate position itself still comes from the GRU. `trial.py` defines the candidate settings and development groups. `chosen.json` fixes the deployed settings for all matched variants.
- `fit.py` updates a residual actor through eight imagined steps. A motion return supplies pathwise gradients. A critic fitted to actual gate events supplies a second gradient. The same action moves the drone relative to both predicted apertures.
- `feedback.py` predicts the next 14 steps and solves a regularized four-coordinate crossing problem with a nonzero preferred forward command when predicted clearance permits it. `test_progress.py` checks this calculation against a dense least-squares solution. `governor.py` limits requested tilt and reduces forward demand for uncertain observations. `spacing.py` checks stale range estimates against the training spacing distribution and leaves extra time for climbs. `racer.py` composes these pieces. No policy optimization runs during the test.
- `search.py` fits 16 feedback settings with symmetric perturbations. The cost is elapsed seconds for a finish or 10 + 0.45 times remaining gates for a loss. To either cost add half the sum of softplus(16 × (0.34 − margin)) over attempted crossings. That extra cost rewards clearance before a miss. Only completed rollouts supply true margins.
- `calibrate.py` ranks four feedback snapshots with the tilt and uncertainty checks active. I added the spacing and climb checks to all three tuned planners after this selection. The rows beginning with old give scores before those two changes.

## Reading the comparisons

| Name in the logs | Decision rule |
|---|---|
| stock, small, legacy, previous | Original PPO, earlier small and large recurrent models, earlier planner |
| initial | New observer, frozen PPO and initial linear correction |
| flight, motion, critic | Matched retraining with both actor losses, motion only or event value only |
| width | New actor trained with a 96-unit observer and zero padding |
| ppo, dreamer | Clipped PPO or the upstream DreamerV3 agent using the same features |
| imitate, imitateppo, imitatemotion | Same residual networks as joint, PPO and BPTT after distillation from their respective planners |
| mpc, reliable | Two validation choices of a transverse linear MPC with a forward speed servo |
| firstplan, tunedppo, tunedmotion | Original controller with the joint, PPO and motion-only actor, each with its own feedback parameters |
| refined, awareppo, awaremotion | Same three actors and feedback, plus the revised planning rule |
| rankppo, rankmotion | Same candidates as the joint actor, independently selected for PPO or motion only. Omit a duplicate if the same setting won. |
| learned, sameclock | Replace the table with the trained error model. In sameclock, use its estimate of the error at a fixed instant instead of at the depth-adjusted arrival time |
| fittedhead | Use the best feedback settings among the full error-head variants on validation |
| noanchor | Remove the pull toward the middle of the swing |
| recover, recoverppo, recovermotion | Apply the chosen recovery rule to the three separately selected actors on the blackout panel |
| planinitial, planppo, planmotion, plancritic, planwidth | Swap a component while holding the joint feedback constants fixed. The 96-unit observer uses the count table since the learned error head reads 320 hidden features. |
| fixed, direct | Initial feedback constants or no crossing solve and no dependent climb brake |
| oldjoint, oldppo, oldmotion | Use the same selected coefficients without spacing or climb checks |
| noprogress, nocruise, nolateral | Remove the forward preference in the correction, the stale approach speed cap or the turn brake |
| noprior, noclimb, norisk, noguard | Omit the spacing, climb, uncertainty or tilt check, respectively |
| noage, nobias | Disable stale-observation feedback gains or the online velocity correction |
| staticpos, noaim | Freeze explicit center motion only during forced outages or remove the arrival shift in the actor inputs |

Staticpos keeps recurrent memory for reacquisition. Noaim changes the target position and the corresponding velocity feature. These are interventions at execution. Replacing the observer also changes the actor’s inputs. Forecast-only baselines never control the aircraft.

## Planner-free policies

Each student starts from a separate trained actor. `apprentice.py` queries the feedback controller and records 680 input features and three desired actions on states visited by both controllers. The input comes from the gate estimates before the planner changes the target. No plan runs at inference. `distilled/` contains a checkpoint, the training curve and the selected validation record per run. The schedule, validation rule and extra simulation budget are in PROTOCOL.md.

In a fresh copy of the archive, keep the chosen teacher settings. To train a student, first set aside the frozen comparison and the supplied students. No other checkpoints need changing.

```sh
mv frozen.json frozen-supplied.json
mv distilled distilled-supplied
python reproduce.py students --methods imitate --seeds 62
```

Use `python reproduce.py students` for all 15 fits. The command skips completed runs. To race a newly trained policy use a new copy with all required checkpoints and the original scores, supplementary race folders and coverage file set aside. See `freeze.py` for the list of evidence it protects.

## Four-second camera outage

The planner is chosen in `chosen.json` from `sensitivity/`. The optional recovery rule uses a separate validation in `backup-dev.csv`. To recalculate that decision run `python select_backup.py`. Check the controller with `python test_reserve.py`. The command `python blackout.py --methods refined recover` replays one specific pair. The full `python reproduce.py extra` command runs all seven controllers in `blackout/`.

`blackout.py` checks the repeated 1.6 and 2 s rows against the main runs. Run `python blackout.py` after the main and stress flights to generate `blackout.json`. The `paired` field subtracts the row from the original joint controller. The `backup` field subtracts the same controller without recovery from its own recovery flight. In `last_seen_ticks` each dot-separated entry represents a crossing during the blackout. The number gives the time since the last detection in decision intervals at the last decision before that crossing. An x means no observation had ever arrived for that gate. See PROTOCOL.md for the pairing rules and the conditional example in `waiting.json`.

## Train the observer

The optional training-tracks.zip contains observations.pt and observations.csv. Extract it in a working copy of this directory. You can instead collect tracks on the CPU with `python gather.py --source previous`. The supplied data were generated on the development platform. Track counts may change when floating point differences change a flight. The code asserts the recorded counts.

I used GPU PyTorch 2.7.0 with high float32 matrix multiplication precision. The five model seeds are 162–166, paired with controller seeds 62–66. Use an isolated environment with an allocated GPU visible to PyTorch. Train one seed at a time. `train_gpu.py` uses a separate output name for short pilots.

```sh
python train_gpu.py --device cpu --steps 10 --seed 1
for s in 162 163 164 165 166
do
  FILTER_WIDTH=320 python train_gpu.py --seed "$s"
  FILTER_WIDTH=96 python train_gpu.py --seed "$s"
  FILTER_WIDTH=320 python fit_envelope.py --seed "$s"
done
```

After extracting the tracks, `python test_envelope.py 162 163 164 165 166` checks that the causal GRU updates reproduce the batched training states. It also checks the ordering of quantiles, horizon interpolation, count-only rule and the oscillator identity over 2 s.

For the input ablation, give the subdirectory access to the same tracks, for example with a local symlink.

```sh
ln -s ../observations.pt without-range/observations.pt
(
  cd without-range
  for s in 162 163 164 165 166
  do
    python ../ablate_range.py --steps 8000 --seed "$s"
  done
)
```

I suppressed change in world depth, relative range and forward drone speed at the encoder. Both versions retain the distance scaling at the decoder. `horizon.py` compares predictors on fixed prefixes from a common PPO policy. `range_check.py` uses a separate group of prefixes for the ablation. The cohort consists of surviving flights with detected gates, so these errors cannot be interpreted as the failure rate of a racing policy.

## Fit the controllers

Return to the CPU environment. Start with the shared camera-best.pt and the observers. `python reproduce.py controllers` fits the three reward variants, the width control and PPO. With observations.pt present, `python reproduce.py select` fits the MPC settings, builds the confidence table from the observer validation split and tunes the three feedback policies. The controller and selection commands accept `--seeds 62` for a short run. Training replaces output checkpoints, so keep your original extraction separate.

The common PPO network has 5,827 parameters. The trainer under bootstrap/instrumented used true gate position, velocity and radius, beginning with a simpler vehicle controller. It ran for 260 updates or 2,662,400 steps. It selected the actor at update 250. The camera curriculum initialized from the shared teacher.pt and the critic in previous.pt. It ran for another 120 updates or 1,228,800 steps and selected update 100 at 1,024,000 steps. These shared costs are outside the eight-round controller budget. I retained both starting checkpoints in bootstrap.

For a refit, give each subdirectory its own RACE_DLL and compile with its own build.py. First run `python learn.py 260` under bootstrap/instrumented. Its best.pt and resume.pt correspond to the role of teacher.pt and previous.pt under bootstrap. Then run `python learn.py 120` in bootstrap. The comparison begins with the resulting camera-best.pt. Exact coefficients can vary across builds.

## DreamerV3

Use a separate Python 3.11 environment with the JAX dependencies in remote-lock.txt. The locked CPU PyTorch build runs the camera and vehicle interface. JAX runs the agent on the GPU. The machine used for this experiment had an NVIDIA A100 40 GB. The library and driver must be compatible with the CUDA 12 JAX build. Use the same compiled MuJoCo library and scoped RACE_DLL as for the other races.

```sh
git clone https://github.com/danijar/dreamerv3.git upstream
git -C upstream checkout e01491fad6434b2245a3b8ca201dd7faedcc458c
python -m pip install -r remote-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
python dreamer.py --pilot --updates 2 --seed 61
for s in 62 63 64 65 66
do
  python dreamer.py --seed "$s"
  python dreamer.py --seed "$s" --test
done
```

I initially launched a linked copy of dreamer.py. Python resolved a course module in the older experiment. The layout check caught this. All five CSVs matched the earlier files byte for byte, so I excluded those runs, recorded the extra time in run-record.json and reran the frozen policies from a clean directory. I checked the imported modules and all 25,600 course, speed and blackout combinations against the joint controller.

The supplied policy.npz files suffice for --test. The upstream agent architecture, RSSM, optimizer and losses are intact. I changed the environment and replay sampler, map actions to a residual of at most 0.22 per axis, and use the action distribution’s prediction with seeded stochastic latent states in evaluation. The size1m preset instantiated 724,909 trained parameters here. The policy file holds 559,982 including the decoder. The encoder, dynamics and policy together hold 466,246. These counts exclude the common GRU and frozen 5,827-parameter starting controller. Use count_weights.py to check the saved arrays for every seed, including equality of the starting controller weights. Each round collects 128 starts and runs 384 updates, each on 16 sequences of 32 observations. A sequence starts with zero memory. Replay can span episodes, with explicit first and terminal markers. This is a feature-based adaptation with a small interaction budget. It does not reproduce an image-based racing result.

## Figures and films

```sh
python reproduce.py forecast
python -m pip install playwright pillow
python -m playwright install chromium
python reproduce.py media
python rebuild_results.py
```

FFmpeg with libx264 must be in PATH to render flight.mp4. The movie uses 200 Hz position and attitude records. The renderer interpolates between physics frames. The interactive replay shows the 10 Hz mask and a one-second prediction from each decision. It starts with the chosen command and continues with nominal requests. It cannot display future camera observations. The regular movie omits overlays. The gate-ID mask, three forecast examples, flight and failure are selected from actual logs. See the selection rules in PROTOCOL.md.

The 3D viewer uses the copies of Three.js and Crazyflow assets under assets, with their license files. I used the mass and inertia from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/blob/main/bitcraze_crazyflie_2/cf2.xml). The rotor blur in the rendering is illustrative. The files flight.mp4 and replay.html can be viewed offline. Neither is a physical drone flight or a hosted Cyberwave run.

## Cyberwave Playground

The scores are local MuJoCo results. The optional Cyberwave asset animates the median successful race using recorded poses. It includes the drone, all eight moving hoops and the measured path, with the camera gap marked in orange. See PLAYGROUND.md. Only the kinematic replay uses the 22 custom joints.

```sh
python playground.py
python verify_twin.py
python test_playground.py
python playground_bundle.py
```

These four commands run offline. The first verifies the replay files using the standard library. The second loads the zipped URDF in MuJoCo and checks every 200 Hz pose. The third uses a local joint recorder to test the playback adapter. The last rebuilds cyberwave-replay.zip. The Cyberwave SDK is optional and only needed if you decide to send poses to an existing browser twin.

## Rendering

The replay reads position, attitude, per-rotor thrust, gate coordinates and terminal state from the 200 Hz recording. The camera and propeller blur are render choices. Propeller phase is inferred, since this simulation records force instead of shaft angle. I fitted F = k RPM² to the 15 nonzero steps in [Bitcraze’s Crazyflie 2.x thrust stand table](https://www.bitcraze.io/documentation/repository/crazyflie-firmware/master/functional-areas/pwm-to-thrust/). I multiplied the scale reading in grams by 0.00981, divided by four, and fitted k through the origin to get approximately 2.433 × 10⁻¹⁰ N/RPM². The renderer integrates each rotor’s angular speed over the logged steps, with alternating signs. The fit does not enter the dynamics, the observations or the score. The blue preview in the web player uses the executed first action and nine nominal actions from the controller. The rendered views are separate from the mask seen by the drone.
