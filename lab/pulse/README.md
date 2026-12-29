# When can I ask for more speed?

My controller previews two moving gates, then decides whether to change the forward command for 200 ms. I trained that last decision using pairs of flights starting from the same simulator state. The label is a change in short return. A gain in the short return can still cost a finish.

For a quick run, [FLY.md](FLY.md) explains the offline simulator kit. [EXERCISE.md](EXERCISE.md) walks through fitting one network in the smaller train-pace.zip. Both work locally with a CPU. Everything here is simulated.

## What changed

I kept three different actor updates and their five sets of weights from the earlier experiments. The joint actor uses both the gradient through the flight model and a gradient estimated from paired actions. The other two use BPTT or PPO. All three get the learned gate model, geometric correction and planner.

I trained a separate two-output network on the flights of each pilot. For each fit I chose a checkpoint on stopping data, then selected the speed and steering checks on separate validation courses. I also kept the earlier configuration for each pilot in the race. Plain BPTT, PPO and the official DreamerV3 residual are different rows from the hybrids. The simulator supplies vehicle state. The gate measurements come from synthetic images. The controller gets no future gate poses or camera outage schedule.

| Source | What to read |
| --- | --- |
| [Design](../tempo/DESIGN.md) and [pilot](../tempo/RESULT.md) | Research and the original development result |
| [Training](TRAINING.md) and [value diagnostic](DECISIONS.md) | Checkpoint criteria, intervention and held-out action estimates |
| [Timing checks](RESERVE.md) and [steering](../steering/CENTERS.md) | How a change in arrival time affects the turn |
| [Protocol](RACING.md) | Nomination, test layouts, timing, comparisons and examples |
| training.json, search.json, test.json | Source and input digests at each stage. These are local records, not a third-party registration. |
| trained/, fits.csv, checks.json | Paired returns, optimizer traces and checkpoint tests |
| choices.json, validation.csv | All 96,000 validation starts in 128-lane block summaries |
| decisions/, decisions.json | Three forced actions on separate prefixes and a repeat of the original. One decision per course and fit. |
| [Age test](VISIBILITY.md), visibility.csv, visibility.json | Single decisions with the veto on older sightings lifted. Same courses and fitted weights. |
| example/ | One development example with a change in the failure outcome |
| layouts.csv, races/ | Test courses, camera schedule, one row per start and timing receipts |
| results.json, panels.csv, pairs.csv | Full results, controller summaries and paired comparisons |
| by-seed.csv, sectors.csv | Variation across fits and times between gate pairs |
| compute.json and latency.csv | Worker seconds and single-stream measurements |
| demo/ and miss/ | Replays of scored starts. The second folder exists only if a run failed. |
| optics-demo.json, optics-miss.json | Onboard masks, commands, nominal trajectories and forecasts. The miss trace only exists if the pilot missed a gate. |
| figure.json | Flight decisions, training pairs and gradient norms displayed in Figure 1 |
| article.json | Input to the article |

The raw race files use 100 ms ticks for start and gap. Peak speed in m/s describes the lateral motion of the gates. Time in seconds has 5 ms resolution. A result of 1 means finished, 2 a state limit, 3 a missed gate and 4 a timeout. Both time and forward speed average over finishers. T90 gives the time by which 90% of all starts finished. A missing T90 means that many did not finish. The paired comparison reports the left controller minus the right controller on shared finishes, plus counts of starts that only one finished.

Each of the twelve main entries faced the same 2,048 test layouts, five fits and six conditions. Conditions reuse layouts. The extra controls run only at 2 m/s with a 1.6 s blackout. In test.json, aliases maps names to distinct configurations. A single configuration can serve as several controls. Neither the command timings nor a rerun for video add a start.

## Audit the results

Extract confirmation.zip, crossgate.zip, refit.zip and pulse.zip into the same clean folder. Run from that folder, one level above pulse/. The first check uses the Python 3.11+ standard library. It recounts the races, shared finishes, splits and deadline results and repeats the leave-one-out test.

    python -m pulse.audit
    python -m pulse.audit_actions

The second check recounts the choices and exact differences in the separate action study, including the cost of blocking a change on an older sighting.

For the remaining commands add experiments.zip, policies.zip and training-tracks.zip to that extraction. Use an isolated Python environment as described in the root README. The numerical tests need NumPy, PyTorch, MuJoCo and SciPy. The LP test checks the analytic speed veto against an independent solver. The other small fixtures check the bootstrap, paired records and ranking code without generating test races.

    python -m pulse.lock training search test
    python -m pulse.audit --full
    python -m pulse.confirm_fit
    python -m pulse.test_reserve
    python -m pulse.test_value
    python -m pulse.test_visibility
    python -m pulse.test_results
    python -m pulse.test_influence
    python -m pulse.finish_curve

To regenerate train-pace.zip from the full extraction run `python -m pulse.lesson`. You can also regenerate the page inputs on a disposable extraction with `python -m pulse.article` followed by `python -m pulse.export_results`.

## Repeat a race

From the complete extraction, choose a fresh sibling folder. This produces a working copy with the scoring inputs but no race outputs. Use the versions in crossgate/backend.json. I used CPython 3.11.6, MuJoCo 3.3.7, PyTorch 2.6.0+cpu, NumPy 1.26.4 and JAX 0.4.33 on Windows. I set CUDA_VISIBLE_DEVICES to an empty string, JAX_PLATFORMS to cpu, OMP_NUM_THREADS and OPENBLAS_NUM_THREADS to 1. See [the build instructions](../bounded/README.md) for RACE_DLL and BRANCH_DLL. Point them at files in your new working copy.

    python -m pulse.replicate score ../race-copy
    cd ../race-copy
    python build.py
    python -m pulse.replicate bind
    python -m pulse.start pulse-62

The last step scores one set of weights at all six conditions. A different build can change a trajectory. The bind step records the local binary alongside its parent digest and the runtime. Use the same build for every rival.

To repeat the full field, install the pinned JAX dependencies, then check out the official DreamerV3 source inside the working copy. The runner verifies the source, runs each Dreamer fit in its own process and checks existing completed files. Budget several CPU hours.

    git -c core.autocrlf=false clone --no-checkout https://github.com/danijar/dreamerv3 upstream
    git -C upstream -c core.autocrlf=false checkout --detach e01491fad6434b2245a3b8ca201dd7faedcc458c
    python -m pulse.replicate run
    python -m pulse.results
    python -m pulse.audit --full
    python -m pulse.show
    python -m pulse.show --miss
    python -m pulse.optics
    python -m pulse.optics --miss
    python -m pulse.figure
    python -m pulse.scene

## Read the forecast

Open pace.html locally. Use the replay controls to choose two pilots, then pause the flight during the camera blackout. The switch draws the joint pilot's prediction on its half of the screen. The small images are the 112 × 84 gate labels as recorded, including dropped frames.

For the median miss, open missed.html#t=4.0&against=old in a browser. This pauses the joint pace pilot beside its previous version at the last control decision before the forced outage ends. Change t to 4.4 to see both after the image returns. The time link affects playback only.

To check the two error measurements and the interrupted-run hashes, run

    python -m pulse.inspection

At 4.0 s the estimated center of gate five was 76.8 cm off at the predicted arrival time. By 4.4 s that error was 1.8 cm. The camera returned at 4.1 s. All six remaining lateral commands were within 0.000001 of the negative limit. At the crossing I missed by 7.0 cm after accounting for the 10 cm body allowance. The two predictions refer to different expected crossing times. The clearance is measured at the actual crossing.

At decision t, the nominal rollout contains the current state and 17 more states, 100 ms apart. For each of the next two gates I find the two samples bracketing the predicted crossing and interpolate both positions at the same instant. The dashed ring is centered on the first gate at that instant. Its fixed 75 cm radius is a display convention. The simulator samples the true radius separately for each gate. The prediction disappears if I lack a crossing, the plane is too close or the rim falls outside the view.

The optics pass has no action output. It reconstructs those two predictions from the saved controller's inputs and verifies the offsets, commands, masks and motion against the controller and score record. It never uses a future pose from the completed race. For a check using only the saved traces, run `python -m pulse.figure` in a complete extraction. The command checks the hashes, frame sequence and two training examples and compares the entire diagram input with figure.json.

The outcome array is separate. It compares the first gate forecast to the 200 Hz replay at the **predicted** arrival time. I sample the logged gate center by linear interpolation. Plane error is the distance in y and z. Depth error is the absolute x error. A positive lag means the actual crossing was later. I leave a null value if there is no crossing prediction or the movie ends before its timestamp. These comparisons run after scoring, with no path back into the pilot.

To check the film, put a copy of the matching Race.mp4 beside the extracted packages as pace.mp4. Run `python -m pulse.audit_video` with NumPy, ffmpeg and ffprobe installed. The check decodes every frame, compares the 4× camera inset against the original labels, and back-projects the blue pixels into the gate plane to measure their distance from the displayed 75 cm rim. It uses the recorded pose and a pinhole camera model independent of the WebGL renderer. This tests the overlay geometry. It says nothing about forecast accuracy.

## Accounting for an interrupted run

Two local validation workers stopped early. I repeated their assignments from the beginning. All 11 completed blocks matched the new runs field by field apart from elapsed time. I counted the 1,408 repeated starts only once in the 96,000 used for selection. The discarded copies took another 165.92 logged worker seconds, plus any time in the unfinished blocks. repetition.json contains the original rows and names the two complete files. compute.json reports the completed jobs.

During the final test I lost the per-command logs of two incomplete PPO runs. I repeated both assignments with the same controller, seeds and courses. Their 16,384 saved starts matched the new files byte for byte and count only once. The discarded runs span another 1,541 worker seconds from creation to last write, excluding startup and the unfinished blocks. To verify the prefixes in restarts.json, read the first prefixBytes bytes of each listed CSV and check the SHA-256 digest against prefixSHA256.

## Collect the branches again

This path is for exact replication in the original runtime. It checks simulator and branch-library digests before training. A new compiler or a different version of a math library can fail these checks. The small training kit works directly from the saved branches. Use that kit if your build differs.

Begin from the full extraction again. This working copy retains the seed 62 pilot as a reference. It omits the 15 new fits, their validation choices and all new test results. The first fit must reproduce the pilot tensors exactly. The final line here runs all 75 combinations of actor, option and seed.

    python -m pulse.replicate train ../pace-copy
    cd ../pace-copy
    python build.py
    python -m branches.build
    python -m branches.test_fork
    python -m pulse.fit joint-62 joint-63 joint-64 joint-65 joint-66
    python -m pulse.fit motion-62 motion-63 motion-64 motion-65 motion-66
    python -m pulse.fit policy-62 policy-63 policy-64 policy-65 policy-66
    python -m pulse.test_flight
    python -m pulse.decision_trace
    python -m pulse.validation --lock
    python -c "import subprocess,sys; subprocess.run([sys.executable,'-m','pulse.validation',*map(str,range(75))],check=True)"

Select the settings and register the test in this copy. Check out the same upstream revision before registration. The decision study evaluates the unfiltered network on separate courses and has no influence on the ranking.

    python -m pulse.validation --collect
    python -m pulse.register
    python -m pulse.decisions joint-62 joint-63 joint-64 joint-65 joint-66
    python -m pulse.decisions motion-62 motion-63 motion-64 motion-65 motion-66
    python -m pulse.decisions policy-62 policy-63 policy-64 policy-65 policy-66
    python -m pulse.value
    python -m pulse.visibility
    python -m pulse.timing
    python -m pulse.replicate run
    python -m pulse.results
    python -m pulse.audit --full
