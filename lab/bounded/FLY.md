## Fly two controllers side by side

This kit also contains the later policies from Table II. From the same directory, after building the simulator, run the following command on a CPU.

```sh
python -m bounded.player --layout 101 --gap 1.6 --speed 2 --seed 62 --modes MODEL_NAMES --out compare.html
```

Open compare.html locally. Pick two pilots, then move the slider to compare at the same instant or press **Replay the gap**. The label below the player compares arrival times at the latest gate both pilots have cleared. A terminated flight freezes on the last state. The masks on the right are the simulated frames sent to the detector. The displayed camera angle is independent of the mask generator.

Use `--layout` from 0 to 999999, `--gap` from 0 to 4 seconds in tenths and `--speed` from 0.5 to 2.5 m/s. Change the output name for each run. This player uses a separate course range starting at 1980000000, so the same layout argument as race_one.py gives a different course. The error estimates and commands are computed from the paired pilot's own observations. Running a new flight does not update any weights.

Try `--modes joint path event clip warm` to compare the paired update to each individual gradient, PPO adapted from the same weights and the imitation start. Compare `--modes joint previewjoint boxjoint previous` to see what processing another set of future commands buys. `--modes mpc reliable ppoactor bpttactor jointactor` compares simpler controllers. DreamerV3 uses a separate JAX environment, so the CPU kit excludes its checkpoint. The article’s paired player includes its precomputed flight.

The runner simulates each group of 128 twice and checks that logging the trajectory left every outcome unchanged. It then exports one lane per controller. Allow more time for the longer previews. The HTML contains the geometry and masks and works offline after generation. selection.json states the validation choices for the scored simulations. For the full evaluation scripts, code and training artifacts use the study archives.
