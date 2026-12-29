# Training and evaluation

## Downloads

Each of these runs on its own. Extract the archive and open the included instructions.

| Task | Download | Where to start |
| --- | --- | --- |
| Fly a new course | [fly.zip](https://github.com/Ehdunhackme/Crazyflie-Racing/releases/download/v1.0.0/fly.zip) | [Build the simulator](#fly-a-new-course) |
| Train on 14,531 pairs of flights | [train-pace.zip](https://github.com/Ehdunhackme/Crazyflie-Racing/releases/download/v1.0.0/train-pace.zip) | Run `python learn.py` with CPU PyTorch |
| Recount 870,400 starts | [recount.zip](https://github.com/Ehdunhackme/Crazyflie-Racing/releases/download/v1.0.0/recount.zip) | Run `python check.py` with Python 3.11 or later |
| Replay the recorded poses in Cyberwave | [cyberwave-replay.zip](https://github.com/Ehdunhackme/Crazyflie-Racing/releases/download/v1.0.0/cyberwave-replay.zip) | Follow [PLAYGROUND.md](../cyberwave/PLAYGROUND.md) |

The [results folder](../results/) has the five CSV tables. For the full training data and checkpoints, use the [seven experiment archives](#reproduce-the-full-experiments) below.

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
| [experiments.zip](https://github.com/Ehdunhackme/Crazyflie-Racing/releases/download/v1.0.0/experiments.zip) | Simulator, training sources, baseline experiments and Table I |
| [policies.zip](https://github.com/Ehdunhackme/Crazyflie-Racing/releases/download/v1.0.0/policies.zip) | Weights for the comparison controllers |
| [training-tracks.zip](https://github.com/Ehdunhackme/Crazyflie-Racing/releases/download/v1.0.0/training-tracks.zip) | Original forecast training observations |
| [confirmation.zip](https://github.com/Ehdunhackme/Crazyflie-Racing/releases/download/v1.0.0/confirmation.zip) | Paired command updates and Table II |
| [crossgate.zip](https://github.com/Ehdunhackme/Crazyflie-Racing/releases/download/v1.0.0/crossgate.zip) | Shared observations and Table III |
| [refit.zip](https://github.com/Ehdunhackme/Crazyflie-Racing/releases/download/v1.0.0/refit.zip) | Gate radius and braking study, Table IV |
| [pulse.zip](https://github.com/Ehdunhackme/Crazyflie-Racing/releases/download/v1.0.0/pulse.zip) | Pace training pairs, decision tests and Table V |

From that directory, start with [the experiment guide](../lab/README.md). Follow the [actor](../lab/branches/PROTOCOL.md), [gate](../lab/crossgate/PROTOCOL.md), [refit](../lab/refit/PROTOCOL.md) and [pace](../lab/pulse/README.md) instructions in order. Run `python -m pulse.audit --full` to check the extracted results. Use a fresh working copy for retraining so the recorded files stay intact.

The full study needs extra dependencies and compute. DreamerV3 uses a [pinned upstream checkout](https://github.com/danijar/dreamerv3/tree/e01491fad6434b2245a3b8ca201dd7faedcc458c) and its own JAX environment. The small exercise and offline replays do not need JAX, a drone or a cloud account.

## Rebuild the motor audio

From the repository root, with NumPy, SciPy and FFmpeg installed, run

```sh
python lab/motor_audio.py track.wav
ffmpeg -i Racing.mp4 -i track.wav -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -b:a 192k -movflags +faststart race-audio.mp4
```

[The trace](../lab/motor_trace.csv) contains elapsed seconds, speed in m/s and the four motor thrusts in newtons every 5 ms. Both laps use course 652559464 and policy seed 63. The second lap starts at 7 s in the video. The camera blackout affects the observations only.

I used [Bitcraze’s bench measurements](https://www.bitcraze.io/documentation/repository/crazyflie-firmware/master/functional-areas/pwm-to-thrust/) to convert each thrust to an estimated shaft speed. The fixture weighed all four motors together, so I look up four times each motor’s thrust. The [synthesizer](../lab/motor_audio.py) integrates each shaft speed to get its phase. The strongest tone is twice the shaft frequency for a two-blade propeller. Air noise, harmonics, reflections and stereo placement are approximations. The clip contains no audio recorded from a physical Crazyflie.
