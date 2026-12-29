# Paired command experiments

This is the second part of the Crazyflie simulation study. I used different layouts for the original results and these comparisons. I had already studied failures in the original races when I designed this experiment. The new test is 2,048 unseen layouts crossed with five fits, six conditions and several controllers. Full details are in [CONFIRMATION.md](CONFIRMATION.md), [the control study](PROTOCOL.md) and [the actor study](../branches/PROTOCOL.md).

## Recount the results

Extract confirmation.zip and run this at its root, one directory above bounded. Python 3.11 or newer is sufficient.

```sh
python -m bounded.audit
```

The script rechecks each score row, the seed and outage schedule, finishes and elapsed times, the shared-success denominators, the eight-second outcomes and the adjusted exact tests. It has no dependencies outside the Python standard library. It does not train policies or recompute bootstrap intervals. Use the files below for the measurements.

| File | Contents |
| --- | --- |
| bounded/confirmation.json | Nominated method, all method IDs and cells, comparisons, code hashes |
| branches/nominated.json | Final validation ranking within each of the three lineages |
| bounded/choices.json, branches/choices.json, branches/preview.json | All earlier validation decisions |
| bounded/layouts.csv | Confirmation schedule in execution order |
| bounded/races/ | Raw attempt logs and CPU, timing, command and digest records |
| bounded/panels.csv | One row per controller, speed and outage, with marginal uncertainty |
| bounded/by-seed.csv | One row for each fit in a cell, including gate totals and T90 |
| bounded/sectors.csv | Paired time change over each consecutive two-gate sector at the primary condition |
| bounded/pairs.csv | Matched gate, finish and elapsed-time changes, left minus right |
| bounded/results.json | All score fields and per-seed contrasts, uncertainty, deadline results |
| bounded/failures.json | Counts by outcome, blackout timing and gate, representative failures |
| bounded/compute.json | Parameter counts, additional training, selection and scoring costs |
| branches/pilot/lens-forecast.csv | Aim errors on earlier development tracks for the two-disk method |
| branches/held/ | Independent interventions for the paired-command diagnostic |
| bounded/tail.py | Descriptive breakdown of the squared error on pairs with different failure flags, calculated after the main analysis |
| branches/signals.json | Contrasts, bin counts, chosen example and intervals for Figure 4 |
| bounded/demo/ | Timestamped commands, simulator tracks, crossings and camera masks |
| bounded/example.json | Exact paired flight, chosen by the lower median rule |
| bounded/article.json | Compact subset used by the website |

All scores are simulated. The drone starts airborne. Result codes 1, 2, 3 and 4 mean finish, state bound, gate miss and timeout. Time is in seconds. Start and gap in race CSVs are 100 ms ticks. Gap in the panel summaries is in seconds. Forward speed is change in x per second for each finish. The ground truth speed parameter is the **peak lateral speed of a gate**. During the blackout the policy still gets pose, velocity, angular rates, motor state and the number of gates passed. The visual input at other times is a synthetic gate mask.

## Verify the models and regenerate the tables

Extract experiments.zip, policies.zip and confirmation.zip into the same empty directory. The first two contain the common controller and simulators. The gate-model training tracks are optional. See the root README for that stage. The first and second studies have separate checksums. The first study uses results.json at the root and this one uses bounded/results.json.

```sh
python -m bounded.audit --full
python -m bounded.lock fit actors feedback warm m_updates signals l_select m_select profiles preview nomination confirmation
```

To recalculate the intervals, install NumPy. Use a second copy for regenerating files. The following commands overwrite generated summaries in that copy. Turn off Python optimization so that the assertions run. The bootstrap and score checks do not use a GPU.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_THREAD_LIMIT=1
python -m bounded.results
python -m bounded.failures
python -m bounded.audit --full
```

For the remaining commands install the dependencies in the parent README. The CPU experiments used PyTorch 2.6.0 and MuJoCo 3.3.7. The development tests use SciPy 1.15.2 for independent optimizers. Local fitting used Python 3.13 on Windows with NumPy 2.3.5. Both the original and follow-up scoring use the original Linux simulator binary. Compilers and different numerical libraries can change the last digits or an occasional marginal crossing. The included audits use the archived measurements.

```sh
python -m branches.signal_report
python -m bounded.budget
python -m bounded.article
python -m bounded.player --film --out two-pilots.html
```

To render the clean 60 fps clip, install the browser dependencies listed for the first film and put FFmpeg and ffprobe on your PATH. Run `python -m bounded.film --proof` for three framing checks. Run `python -m bounded.film` for the film and two posters. The script compares the replay with its logged trial, samples the saved 200 Hz poses, and holds for 0.35 s after the finish. Run `python -m bounded.film --check` to inspect the stream. Use a clean extraction of the archives. The script refuses to replace existing outputs.

Open two-pilots.html directly. Choose any two pilots to compare their decisions at the same instant. The shared clock continues after the first flight ends. Building this player from logged data does not require another simulation. Use fly.zip on its own for a smaller runnable CPU demonstration and instructions to try new layouts.

## Repeat the flights

From the original clean extraction make a separate working copy. Workcopy always requires a new destination and omits scored CSVs in score mode. It does not copy virtual environments. Use a compiler supporting C++17 and OpenMP. The example below assumes Linux. For Windows, use the same Python commands with MinGW-w64 and set RACE_DLL and BRANCH_DLL in PowerShell to absolute paths to race.dll and branches/fork.dll.

```sh
python -m bounded.workcopy score ../repeat-races
cd ../repeat-races
export RACE_DLL="$PWD/race.so" BRANCH_DLL="$PWD/branches/fork.so"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1
python build.py
python -m bounded.probe joint boxjoint previewjoint ppoactor
python -m bounded.race joint --seeds 62
```

The probe uses development data only. For each role it evaluates the same batch with and without the command logger and requires identical outcomes. The score runner checks all file hashes before running and skips an existing complete CSV only after validating it. The following loop scores the whole experiment, which takes hours. Keep confirmation.json unchanged. No random seed or policy is chosen by the wrapper.

```sh
for pilot in $(python -c "import json; print(*json.load(open('bounded/confirmation.json'))['policies'])"); do
  if [ "$pilot" != dreamer ]; then
    python -m bounded.race "$pilot" || exit 1
  fi
done
```

Install the pinned upstream DreamerV3 source and dependencies from the parent README in its separate environment. Use the **same working directory and simulator binary** for this block. Set the JAX backend to CPU and leave GPU devices hidden. The policy parameters are unchanged. This stage uses float32 for CPU inference. Training and the first experiment used bfloat16 on the GPU.

```sh
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
python -m bounded.probe dreamer --cpu
for s in 62 63 64 65 66; do python -m bounded.race dreamer --cpu --seeds "$s" || exit 1; done
```

Run the results, failures and audit commands above. To record the predeclared example, use `python -m bounded.capture --choose`, then `python -m bounded.capture` in the normal CPU environment and `python -m bounded.capture --dreamer --cpu` in the JAX environment. These replays are compared to the original score rows before export. Run `python -m bounded.latency` separately in the CPU environment. It times individual decisions after a detector fit on a fixed development history. The recorded ticks do not measure end-to-end latency.

## Refit the additional policies

This path starts from the first study’s saved models. From the clean extraction use another destination, separate from the replay copy. Use the same CPU environment and thread limits. The snapshot simulator only runs during training, the action-cost diagnostic and tests. Individual pilot files are included for debugging and numerical tests. The fitting commands below start from the original students and the unmodified previous policies. They do not initialize from a pilot.

```sh
python -m bounded.workcopy train ../repeat-training
cd ../repeat-training
export RACE_DLL="$PWD/race.so" BRANCH_DLL="$PWD/branches/fork.so"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1
python build.py
python -m branches.build
python -m bounded.lock fit
python -m branches.manifest
python -m bounded.lock profiles
python -m bounded.test_box --scipy
python -m bounded.test_learn
python -m branches.test_fork
python -m branches.test_student
python -m branches.test_paired
python -m branches.test_limits
python -m branches.test_objective
python -m branches.test_lookahead
python -m branches.test_tangent
python -m branches.test_reach
python -m branches.test_lens
python -m bounded.test_metrics
python -m bounded.test_confirmation
python -m bounded.learn
python -m bounded.check_fit
python -m bounded.test_policy
python -m bounded.diagnose
python -m bounded.select --lock
python -m bounded.select
for parent in imitate imitatemotion imitateppo; do python -m branches.warm --parent "$parent" || exit 1; done
python -m branches.check_fit warm
python -m branches.train --modes joint path event
python -m branches.ppo
python -m branches.train --parent imitatemotion --modes path
python -m branches.ppo --parent imitateppo
python -m branches.close_updates
python -m branches.signals test
python -m branches.signals lock
python -m branches.signals run
python -m branches.signal_report
python -m branches.lock_selection
python -m branches.select
python -m branches.preview_grid --lock
python -m branches.preview_grid
python -m branches.nominate --lock
python -m branches.nominate
python -m bounded.confirm
```

The training copy preserves the fixed preview grid, its pilot summaries and the development report in branches/pilot/lens-forecast.csv, as recorded in bounded/profiles.json. To regenerate that report separately, unpack training-tracks.zip in another copy, move the existing CSV aside and run `python -m branches.lens_data`. The preview settings do not read the report at inference.

The new confirmation manifest locks the locally selected policies before evaluation. Refit runs have fresh timestamps, machine-specific compute times and potentially different checkpoint choices. Score those models from this working directory with the same probe and race commands, without importing any previous race rows. Keep their results separate from the original test.

## Export the flight for Cyberwave

From a complete extraction with the demo tracks and the first study's meshes, run `python -m bounded.twin`. This makes paired-twin.zip. I used the same lower median finish for the movie, the interactive replay and the importable scene. The script checks the position of all eight rings and the drone at every recorded frame in MuJoCo. It checks the transmission schedule against a local recorder. Unpack the outer file and follow PLAYGROUND.md for the optional upload. It is a kinematic replay. None of these tests starts a hosted session or controls a physical drone.

Run `python -m bounded.export_results` after generating article.json to get the public table as paired-results.csv. Use `--shared` for the final experiment after extracting crossgate.zip. Each flight belongs to a single row. The reference is the validation choice in the ref column. Time differences subtract the row's time from the reference. All-start percentiles count a failure as infinite. A blank percentile or endpoint means insufficient finishes for a finite quantile. A blank comparison on the reference row means the two methods are identical. The intervals resample training fits and courses together across methods.
