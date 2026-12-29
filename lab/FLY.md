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
