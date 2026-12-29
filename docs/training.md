# Training and evaluation

## Train the pace network

From the repository root, with Python 3.11 and CPU PyTorch installed, run

```sh
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python fit/learn.py --out learned
```

This fits the 14,114-parameter network on 14,531 recorded pairs. The two flights in a pair start in the same simulator state. One changes forward tilt for 200 ms. The target is the difference in return after 1.6 seconds. The [exercise](../fit/README.md) includes the stopping rule and the check against the reference weights. Use a fresh output directory for each fit.

## Fly a new course

Use Python 3.11 on Linux x86-64 with g++ and OpenMP. From the repository root, or the extracted fly.zip directory without the first line, run

```sh
cd lab
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==1.26.4 mujoco==3.3.7
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
export OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RACE_DLL="$PWD/race.so"
python build.py
python -m pulse.play --layout 101 --speed 2 --gap 1.6 --seed 62 --out race.html
```

On Windows use MinGW-w64 g++ and PowerShell. Create the environment with `python -m venv .venv`, activate with `.\.venv\Scripts\Activate.ps1` and set `$env:RACE_DLL="$PWD/race.dll"` before building. Open `race.html` with WebGL 2. Choose a new file name for each race. See [layout and controller options](../lab/pulse/FLY.md).

## Reproduce the full experiments

The checkout includes the simulator, training and evaluation code, replay weights, the final race logs and the small training exercise. For the original inputs and intermediate results, download the [v1.0.0 release](https://github.com/Ehdunhackme/Crazyflie-Racing/releases/tag/v1.0.0). Verify the downloads against SHA256SUMS. Extract these seven archives into **one new directory**. Keep the checkout separate. The two copies of observations.csv are identical.

| Archive | Contents |
| --- | --- |
| experiments.zip | Simulator, training sources, baseline experiments and Table I |
| policies.zip | Weights for the comparison controllers |
| training-tracks.zip | Original forecast training observations |
| confirmation.zip | Paired command updates and Table II |
| crossgate.zip | Shared observations and Table III |
| refit.zip | Gate radius and braking study, Table IV |
| pulse.zip | Pace training pairs, decision tests and Table V |

From that directory, start with [the experiment guide](../lab/README.md). Follow the [actor](../lab/branches/PROTOCOL.md), [gate](../lab/crossgate/PROTOCOL.md), [refit](../lab/refit/PROTOCOL.md) and [pace](../lab/pulse/README.md) instructions in order. Run `python -m pulse.audit --full` to check the extracted results. Use a fresh working copy for retraining so the recorded files stay intact.

The full study needs extra dependencies and compute. DreamerV3 uses a [pinned upstream checkout](https://github.com/danijar/dreamerv3/tree/e01491fad6434b2245a3b8ca201dd7faedcc458c) and its own JAX environment. The small exercise and offline replays do not need JAX, a drone or a cloud account.
