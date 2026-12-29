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
