# Fly a new course

This CPU example runs the selected policy in MuJoCo and writes one HTML replay. It contains the same five sets of weights as the main experiment. It uses a separate set of course numbers. Changing controls in the viewer switches between recorded runs. To change the conditions and rerun the policy, run the command again with different arguments.

Start in an empty folder and extract fly.zip. These commands assume Python 3.11, g++ with OpenMP and Linux x86-64. No drone, GPU, external model or website account is required.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==1.26.4 mujoco==3.3.7
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
export OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RACE_DLL="$PWD/race.so"
python build.py
python test_camera.py
python race_one.py --layout 101 --speed 2 --start 3.2 --gap 1.6 --seed 62 --out race.html
```

On Windows use MinGW-w64 g++ on PATH. In PowerShell create the environment with `python -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`. Use `$env:RACE_DLL="$PWD\race.dll"` in place of the export lines. With Python 3.13 use NumPy 2.3.5. I tested with MuJoCo 3.3.7 and PyTorch 2.6.0. The simulated track and sensors use the same seed on both platforms. Numerical rounding can still change a close result.

Open race.html in a browser with WebGL 2. Click **Replay the gap**. The main view shows the world. Sensor pixels are the gate mask the tracker received. The dots show an open-loop projection. Switch between predicting gate motion and holding the last estimate. The second pair compares continuing with waiting for another sighting. Sometimes the recovery rule never activates.

## Try a longer outage

```sh
python race_one.py --layout 101 --gap 4 --out long-gap.html
```

The layout is an integer from 0 to 999999. The code adds 1970000000 to the number to keep it separate from the article's test suites. Use --speed for the peak lateral gate speed in metres per second, from 0.5 to 2.5. The article tests 1, 1.5 and 2. Use --start between 1.8 and 4.4 seconds and --gap between 0.1 and 4 seconds, both in 0.1 s increments. Use --seed from 62 to 66 to change the fitted policy. Choose a new output filename for each run.

The simulator evaluates 128 lanes together, as it did during the experiment. The replay records lane zero. It calculates three trajectories with the same initial state and gate motion and makes no changes to the weights or race tables. The safety checks in the code only apply inside the simulation. The model expects state measurements and a labeled mask that a stock Crazyflie cannot supply.

See the full experiments archive for training, the other controllers and the race logs. The rendering uses Three.js and Crazyflow geometry. Both licenses are under assets/.

## Fly two controllers side by side

This kit also contains the later policies from Table II. From the same directory, after building the simulator, run the following command on a CPU.

```sh
python -m bounded.player --layout 101 --gap 1.6 --speed 2 --seed 62 --modes previewjoint ppoactor bpttactor mpc joint previous motion previewpolicy --out compare.html
```

Open compare.html locally. Pick two pilots, then move the slider to compare at the same instant or press **Replay the gap**. The label below the player compares arrival times at the latest gate both pilots have cleared. A terminated flight freezes on the last state. The masks on the right are the simulated frames sent to the detector. The displayed camera angle is independent of the mask generator.

Use `--layout` from 0 to 999999, `--gap` from 0 to 4 seconds in tenths and `--speed` from 0.5 to 2.5 m/s. Change the output name for each run. This player uses a separate course range starting at 1980000000, so the same layout argument as race_one.py gives a different course. The error estimates and commands are computed from the paired pilot's own observations. Running a new flight does not update any weights.

Try `--modes joint path event clip warm` to compare the paired update to each individual gradient, PPO adapted from the same weights and the imitation start. Compare `--modes joint previewjoint boxjoint previous` to see what processing another set of future commands buys. `--modes mpc reliable ppoactor bpttactor jointactor` compares simpler controllers. DreamerV3 uses a separate JAX environment, so the CPU kit excludes its checkpoint. The article’s paired player includes its precomputed flight.

The runner simulates each group of 128 twice and checks that logging the trajectory left every outcome unchanged. It then exports one lane per controller. Allow more time for the longer previews. The HTML contains the geometry and masks and works offline after generation. selection.json states the validation choices for the scored simulations. For the full evaluation scripts, code and training artifacts use the study archives.


## Try the shared gate model

After building the simulator in this directory, run a camera blackout on a fresh course.

```sh
python -m crossgate.play --layout 101 --speed 2 --gap 1.6 --seed 62 --out race.html
```

Open race.html. All four policies start in the air, with the same gates, wind and initial state. The first three use the later readout, each with the settings it selected on its own validation flights. The last one is the earlier joint controller from Table II. I timed them independently. The player aligns the recorded trajectories on one clock. Use **Replay the gap** to catch the moment the masks go blank.

Try holding the actor fixed. This command changes what it knows about the other gates.

```sh
python -m crossgate.play --layout 303 --modes shared isolated masked original --out context.html
```

Use `--modes shared noend` to isolate the change in the final approach. Compare `shared motion policy mpc` on a different course or try a longer outage. The allowed layout numbers, seeds, speed and gap follow the same conventions as bounded.player. Use a fresh HTML filename each time. Running a flight updates no weights. No cloud account, connection to a drone or GPU is required.

## Delayed correction study

Use the most recent joint policy on a course you choose. Run the command at the root of this kit, with the CPU simulator libraries configured as above.

    python -m refit.play --layout 18 --speed 2 --gap 1.6 --seed 62 --out pass.html

Open pass.html in your browser. Change the output name for each run. The first three controllers have separate selections for paired training, BPTT and PPO. "old" is the prior shared-observer pilot. Try combining --modes refit learned history shared original for alternative gate estimators on the same actor and pace. If the selected estimator is included twice, drop the duplicate name. "nobrake" removes the new pace correction and leaves the original preview and actuator limits in place. All settings are stored in refit/play.json.

These are new courses and no results are added to the reported tests. DreamerV3 needs JAX and the upstream code and is available in the full experiment instructions only. This kit sends no commands to hardware.

## The learned pace experiment

From the kit root, use the same environment and the same compiled simulator as above. This runs the three learned pilots and my previous joint pilot on a new course. Nothing here uses a radio or connects to a robotics service.

    python -m pulse.play --layout 101 --speed 2 --gap 1.6 --seed 62 --out race.html

Open race.html and drag the timeline. The controls switch viewpoints and change which flights to compare. The simulator runs locally. The file contains the trajectories, 112 × 84 image masks and renderer. Once generated it needs no server.

    python -m pulse.play --modes pulse old ppoactor bpttactor mpc --layout 42 --out pace-check.html
    python -m pulse.play --modes pace turn room both --seed 65 --layout 303 --out checks.html

The second command compares the four learned joint options. All use the same actor, learned forecast and pace head. The difference is whether to check the turn, the forward request, both or neither. Use `python -m pulse.play --help` for more choices. Two names can point to exactly the same policy after validation. Pick distinct policies for one playback. Use a fresh output name on each run.

You can try layout numbers from 0 to 999999, peak lateral gate speeds of 0.5 to 2.5 m/s and outages of 0–4 s in 0.1 s increments. This goes beyond the six conditions I tested. The seed selects a set of model weights. The layout controls the actual course and onset of the outage. The course numbers for this tool are separate from the measured tests. DreamerV3 requires its separate JAX environment and weights, so it appears in the scored replays and the experiment archive only.
