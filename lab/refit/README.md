# Estimating a moving gate and choosing when to accelerate

This directory contains my last Crazyflie simulation study. I started from the paired policy, the other two policy updates and the shared gate model in the preceding experiments. The new trainable part estimates how much to trust a two-step geometric fit. It has 3,797 parameters. The pace controller can change the first command of a 17-step preview. All flights are simulated.

The motivation and references are in [READING.md](READING.md), [GAIN.md](GAIN.md), [RECOVERY.md](RECOVERY.md), [FRESH.md](FRESH.md) and [PROGRESS.md](PROGRESS.md). I fixed the forecast experiment in [PROTOCOL.md](PROTOCOL.md) and the subsequent racing study in [RACING.md](RACING.md).

## Check the data

Extract confirmation.zip, crossgate.zip and refit.zip into one clean directory. Run from the root, one level above refit/. The first check uses Python 3.11 or later and the standard library. It reads the unrounded race data, recomputes the counts and paired differences, verifies the timing splits, repeats the omission tests and checks the deadlines. It doesn’t run the simulator.

    python -m refit.audit

For full verification add experiments.zip, policies.zip and training-tracks.zip to the same extraction. These supply the original training data, controller weights and simulator sources. Use a fresh environment. The root README describes the required build tools and dependencies. I used CPU-only builds for the last two stages. Each local manifest gives a set of expected file digests. A matching SHA-256 verifies file identity. It cannot prove the time of an experiment.

    python -m refit.locks training diagnostic search test
    python -m refit.audit --full
    python -m refit.check_predictions
    python -m refit.predictions
    python -m refit.test_geometry
    python -m refit.test_stream --series trained
    python -m refit.test_reserve
    python -m refit.test_reference
    python -m refit.test_correction
    python -m refit.test_results
    python -m refit.test_influence
    python -m refit.finish_curve

The stream test compares a replay of the detector track to the same prefixes used offline. The steering tests compare the polygon calculation with independent linear programs. The scoring tests use synthetic fixtures that never enter the reported results.

| File | Read it for |
| --- | --- |
| training.json, diagnostic.json, search.json, test.json | Fixed inputs, code, plans and earlier dependencies at each step |
| trained/ | All five gain networks, training curves and checkpoint criteria |
| forecast/ and forecasts.json | Two upcoming gates at five horizons under common and independent motion |
| approach.csv and alarms/ | Validation failures and passive checks of the steering threshold on one full validation panel |
| braking/, extra/, optional/, uniform/ | All pilot settings and summaries, including slower and less reliable alternatives |
| validation.csv and choices.json | The selection order and one set of controls for each actor |
| layouts.csv and races/ | Every test start, exact course pairing, result, time, control counters and primary gate times |
| panels.csv, pairs.csv, by-seed.csv, sectors.csv | Means, paired differences, per-fit counts and time taken by each pair of gates |
| results.json | Unrounded scores, intervals, deadline checks, order sensitivity and failure locations |
| compute.json and latency.csv | Actual worker time and replay measurements for one stream |
| demo/ and miss/ | The lower median completion and, if available, an example miss |
| article.json | Numerical inputs to the local article and plots |

Speed in a race CSV is the gate's peak lateral speed in m/s. The gap and start are in 100 ms command ticks there and in seconds in panels.csv. The result codes are 1 for a finish, 2 for a state limit, 3 for a gate miss and 4 for a timeout. A gate miss stops the run. A speed of zero in a forecast CSV selects independent gate frequencies and amplitudes. Those targets move.

There are 1,536 distinct race layouts. Reusing one with five policies gives five starts on one course. The same IDs recur under all six conditions. I rank by gates, finishes, then elapsed time over finishers. The 90th percentile counts failed starts as infinite. Average times on common finishes exclude cases either method lost. The eight-second comparison asks whether all five policies finished that course by the deadline. More details are in RACING.md.

### Which validation misses were the same course?

The article follows three misses by the moderate joint pilot at gate five. I selected this example after I observed the validation misses. The four settings and their selection rule were already locked. Nothing here enters selection or scoring. I reran every 128-lane block where a joint controller missed, 13 blocks in all. It took 119.61 seconds of wall time on a separate worker during validation. Those repeat starts are excluded from the flight counts. `validation_trace/log.csv` contains the last 22 commands for every miss and the forecast errors at the actual gate plane. In each row, positive dy or dz means the forecast coordinate exceeded the true center there. The miss margin is the usable radius minus the distance from the center. Positive means clearance.

Run `python -m refit.check_trace` to match the validation counts, seed pairs, trajectory and camera timing without running the model. To repeat the 13 simulations in the original scoring environment, make a new, empty tracechecks directory in the root of the extraction and run `python -m refit.validation_trace.compare`. It writes to tracechecks, leaving the published measurements alone. Only the offline logger queries the actual gate position, after the simulator has stopped. The last frame with a correction can precede the crossing by less than one control tick.

## Fly a new course

For a small offline simulation use the separate fly.zip kit and follow [FLY.md](FLY.md). It does not require JAX, the training data or any physical device.

## Reproduce the flights

From a complete extraction, put the new experiment in a fresh sibling directory. A new build can change a trajectory. Use one simulator and one runtime for every competing controller. I used the pinned Python 3.11.6 CPU environment in crossgate/backend.json, with NumPy 1.26.4, PyTorch 2.6.0+cpu, MuJoCo 3.3.7 and JAX 0.4.33. The separate CPU wheel and build instructions are in the earlier READMEs. Leave RACE_DLL unset for a fresh local Windows build or point it at the new copy. On Linux set RACE_DLL to the absolute path of race.so in the new copy. Leave CUDA_VISIBLE_DEVICES empty and set JAX_PLATFORMS to cpu. Limit numerical library thread counts to one.

    python -m refit.replicate score ../fit-copy
    cd ../fit-copy
    python build.py
    python -m refit.replicate bind
    python -m refit.start refit-62

That last step runs a single seed. To repeat the entire field, check out the pinned official DreamerV3 source in the new copy. The runner checks the source digests and the inference backend. Each Dreamer fit runs in a separate process. A completed controller and seed with a verified receipt can be skipped. Budget several CPU hours.

    git -c core.autocrlf=false clone --no-checkout https://github.com/danijar/dreamerv3 upstream
    git -C upstream -c core.autocrlf=false checkout --detach e01491fad6434b2245a3b8ca201dd7faedcc458c
    python -m refit.replicate run
    python -m refit.results
    python -m refit.audit --full
    python -m refit.show
    python -m refit.show --miss

## Fit the gain again

Start again from the complete extraction. The train copy contains the prior observer, the earlier validation exercises that motivated the settings, and the original observations. New gain weights, validation scores and final race data are excluded. The 62 pilot is kept as development evidence. It is never used as the initial weights of a formal fit. For the original run I used the earlier Python 3.13 CPU environment for training and the forecast diagnostics and then switched to the 3.11.6 flight environment for selection and racing.

    python -m refit.replicate train ../gain-copy
    cd ../gain-copy
    python build.py
    python -m refit.locks --train
    python -m refit.fit trained 62 63 64 65 66
    python -m refit.locks --diagnostic
    python -m refit.forecast
    python -m refit.stats
    python -m refit.check_predictions
    python -m refit.shortlist
    python -m refit.validation --lock
    python -m refit.validation

Check out the same upstream revision here before running the following commands.

    python -m refit.register
    python -m refit.replicate run
    python -m refit.results
    python -m refit.audit --full

To recompute the article from the supplied measurements, make another disposable copy of the extraction and run refit.results, refit.cost, refit.article and refit.export_results as modules. They write the aggregate files in that copy. Run refit.film with --proof to check the view and without arguments for the full video. See the parent README for rendering dependencies. The optional refit.twin exporter produces a replay for Cyberwave Playground. It validates poses locally and sends nothing to a robot or to a hosted service.
