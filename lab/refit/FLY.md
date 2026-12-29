## Delayed correction study

Use the most recent joint policy on a course you choose. Run the command at the root of this kit, with the CPU simulator libraries configured as above.

    python -m refit.play --layout 18 --speed 2 --gap 1.6 --seed 62 --out pass.html

Open pass.html in your browser. Change the output name for each run. The first three controllers have separate selections for paired training, BPTT and PPO. "old" is the prior shared-observer pilot. Try combining --modes refit learned history shared original for alternative gate estimators on the same actor and pace. If the selected estimator is included twice, drop the duplicate name. "nobrake" removes the new pace correction and leaves the original preview and actuator limits in place. All settings are stored in refit/play.json.

These are new courses and no results are added to the reported tests. DreamerV3 needs JAX and the upstream code and is available in the full experiment instructions only. This kit sends no commands to hardware.
