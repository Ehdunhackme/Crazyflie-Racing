## The learned pace experiment

From the kit root, use the same environment and the same compiled simulator as above. This runs the three learned pilots and my previous joint pilot on a new course. Nothing here uses a radio or connects to a robotics service.

    python -m pulse.play --layout 101 --speed 2 --gap 1.6 --seed 62 --out race.html

Open race.html and drag the timeline. The controls switch viewpoints and change which flights to compare. The simulator runs locally. The file contains the trajectories, 112 × 84 image masks and renderer. Once generated it needs no server.

    python -m pulse.play --modes pulse old ppoactor bpttactor mpc --layout 42 --out pace-check.html
    python -m pulse.play --modes pace turn room both --seed 65 --layout 303 --out checks.html

The second command compares the four learned joint options. All use the same actor, learned forecast and pace head. The difference is whether to check the turn, the forward request, both or neither. Use `python -m pulse.play --help` for more choices. Two names can point to exactly the same policy after validation. Pick distinct policies for one playback. Use a fresh output name on each run.

You can try layout numbers from 0 to 999999, peak lateral gate speeds of 0.5 to 2.5 m/s and outages of 0–4 s in 0.1 s increments. This goes beyond the six conditions I tested. The seed selects a set of model weights. The layout controls the actual course and onset of the outage. The course numbers for this tool are separate from the measured tests. DreamerV3 requires its separate JAX environment and weights, so it appears in the scored replays and the experiment archive only.
