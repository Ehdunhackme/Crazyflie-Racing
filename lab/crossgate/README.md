# Sharing a speed estimate across gates

I kept the paired flight policy fixed and trained a decoder that can use the other gate histories. I changed the pace controller too. To separate those effects I ran both changes together and also removed each one. [READING.md](READING.md) gives the motivation, [PROTOCOL.md](PROTOCOL.md) fixes the readout experiment, [RACING.md](RACING.md) describes the subsequent racing protocol and [PACE.md](PACE.md) derives the extra steering check. These tests use simulated Crazyflie flights on new courses. No policy sees a course index, a speed label or the time until the camera returns.

## Check the scores

Extract confirmation.zip and crossgate.zip into one directory. Run the following at the root with Python 3.11 or later. The standard library audit reads the course list and recomputes all race counts, comparisons, gate-pair times and 8 s deadline counts. It uses the independent functions in bounded/audit.py.

```sh
python -m crossgate.audit
```

For the provenance and models add experiments.zip, policies.zip and training-tracks.zip. The latest study depends on all four earlier bundles. Verify the inventories before loading weights. Keep the extracted evidence intact. The root code belongs to the first test, bounded and branches to the second and crossgate to the third.

```sh
python -m crossgate.audit --full
python -m crossgate.seal readout diagnostic search test
```

The test.json manifest records file digests, choices, simulator binary digest, comparisons and the order of the primary draws. The three other manifests lock earlier stages. The records are local SHA-256 inventories. A matching digest is a check on file identity, not independent proof of when the experiment happened.

| File | Contents |
| --- | --- |
| trained/ | All ten 89,682-parameter decoders, optimization curves and validation scores |
| trial/, check/, depth/ | Development runs, including the discarded geometry model |
| forecast/ | One query per controller fit, course, motion setting and next gate, including eligibility flags |
| forecasts.json | Mean errors and intervals at five horizons, by slot and number of sightings |
| validation.csv and choices.json | All pace candidates for all three lineages and the selection order |
| backend.json | Upstream source digests, environment versions and the two-runtime development check |
| races/ | One row per start and a paired JSON file with telemetry, binary digest and process timing |
| panels.csv | Means, finish rates and quantiles across 2,048 courses and five fits |
| pairs.csv and sectors.csv | Left minus right on matched trials, plus changes over pairs of gates |
| results.json | Full estimates, deadline test, seed breakdowns, intervals and diagnostics |
| latency.csv and compute.json | Replay timings and counts from the training and scoring logs |
| demo/ | Lower median completion under the selected paired policy, with the same draw for the other pilots |

In the race CSVs, speed is peak gate speed in m/s. The camera outage start and duration are in command ticks of 0.1 s. In panels.csv the gap is in seconds. The result codes are finish (1), state limit (2), missed gate (3), and timeout (4). The first two axes of a score tensor are fit and course. The forecast CSVs also contain an independent-motion condition labeled 0. That value chooses the generator distribution. It does not mean the gates are stationary.

### Checking the old selections in a different Python version

I made the earlier selections under CPython 3.13. When registering these flights under 3.11 the earlier strict equality check stopped before the first test. I checked the original selection code again under 3.13 and audited all four selection tables under both runtimes with `python -m crossgate.nominees`. This check needs the complete extraction with the ML dependencies below.

In 3.11 I found 104 differences, all in the average of the per-block 1st percentiles of clearance. The largest absolute difference was 1.12 × 10⁻¹⁶ m or less. Python changed how it [sums floats in 3.12](https://docs.python.org/3/library/functions.html#sum). The verifier allows a rounding difference of 10⁻¹⁵ for that one diagnostic. All counts, times, rankings and choices must match exactly. The verifier still checks the SHA-256 digests of the original files. I didn’t change those files.

## Repeat flights

For an interactive run on another course the small fly.zip kit is enough. See [FLY.md](FLY.md). For a score replication, install the CPU dependencies listed in the root README and the Dreamer dependencies in backend.json and use a fresh folder next to the extracted archives. The binary stays local. In a fresh shell, leave RACE_DLL unset to use the local build. If you have already set it, point it at a new file inside the copy before running build.py. On Linux I used `export RACE_DLL="$PWD/race.so"` after changing into each copy. A new build may give slightly different trajectories. The bind command checks the original locked files and binds a new scoring manifest to your simulator binary while recording the original digest. It refuses to replace an existing test or race folder.

```sh
python -m crossgate.replicate score ../shared-copy
cd ../shared-copy
git -c core.autocrlf=false clone --no-checkout https://github.com/danijar/dreamerv3 upstream
git -C upstream -c core.autocrlf=false checkout --detach e01491fad6434b2245a3b8ca201dd7faedcc458c
python build.py
python -m crossgate.platforms
python -m crossgate.replicate bind
python -m crossgate.start shared-62
```

The last command runs all conditions for only one seed. The upstream repository is only required for a full reproduction, including the DreamerV3 controller. The offline kit excludes that dependency. I used CPython 3.11.6, NumPy 1.26.4, MuJoCo 3.3.7, PyTorch 2.6.0+cpu and JAX and jaxlib 0.4.33 for the final races. Download the PyTorch wheel from the CPU index. Use prebuilt jit dependencies for your own platform, with the exact JAX versions listed in backend.json. When changing the simulator build, run all policies in the same new runtime. The score runner verifies each binary and capture. It also checks the contents of the upstream source files against the pinned revision before starting a Dreamer process. To complete the full experiment, run the next commands. This takes many CPU hours. A completed, digest-verified controller and seed will be skipped. The last command generates a new interactive replay at the lower median completion time.

```sh
python -m crossgate.replicate run
python -m crossgate.results
python -m crossgate.audit --full
python -m crossgate.show
```

## Refit the readouts

Start from the original, complete extraction with the parent policies and observation tracks. The train copy leaves out the later decoder fits, diagnostic results, pace selection and race outcomes. I used PyTorch 2.6 on CPU. Use SciPy for the independent LP and derivative checks.

```sh
python -m crossgate.replicate train ../readout-copy
cd ../readout-copy
git -c core.autocrlf=false clone --no-checkout https://github.com/danijar/dreamerv3 upstream
git -C upstream -c core.autocrlf=false checkout --detach e01491fad6434b2245a3b8ca201dd7faedcc458c
python build.py
python -m crossgate.test_observer
python -m crossgate.test_arrival
python -m crossgate.test_pace
python -m crossgate.test_results
python -m crossgate.fit trained --rounds 3600 --seeds 62 63 64 65 66
python -m crossgate.close_fit
python -m crossgate.forecast
python -m crossgate.forecast_stats
python -m crossgate.development
python -m crossgate.validation --lock
python -m crossgate.validation
python -m crossgate.register
```

For this study I used the original Python 3.13 CPU training environment for readout fitting and forecast diagnostics, then switched to the Python 3.11.6 environment before crossgate.development for all pace pilots, selections and races. This last command creates a new scoring manifest. Use python -m crossgate.start with the method and seed keys from that file. To regenerate the reports from the archived measurements with no simulation, use a disposable copy of the complete extraction and run python -m crossgate.results followed by python -m crossgate.audit --full. The results script replaces the summary files in that copy.

The 5,000 draws reuse the previous study's bootstrap algorithm. Fits and courses are resampled independently, while methods stay paired. The eight-second cutoff and time with at least 90% of all starts finished were decided before racing. A race can end at a gate, at a vehicle state limit or at the time limit. There is no physical drone in the loop.

## Replay the same flight

In a complete extraction, run `python -m bounded.twin --shared` to make shared-twin.zip. This is the source of the Cyberwave replay download. Unzip it and see PLAYGROUND.md. The inner URDF package uses the same lower median finish and camera outage as shared.html. Each joint sample is checked against the scored flight locally. A recorder stands in for the service. No training happens in the visualization.

For a development check of the official policy on the original Windows environment, run `python -m crossgate.verify_agent` in a fresh score copy. The script compares one flight batch with the CPU runtime check in backend.json. It requires identical local library hashes and deliberately avoids the test courses.

The influence field of each results.json panel contains the ranking after removing one course or one fit at a time. The full key holds the same twelve entrants throughout. The all key also includes the primary-condition controls. Run `python -m crossgate.test_influence` for a separate comparison to deleting rows directly. No new flights or fits are generated.
