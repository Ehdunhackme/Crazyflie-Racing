# Would you accelerate here?

You can train the small network that makes this decision. It sees what the drone and the pilot knew when the command was issued. It predicts the effect of asking for a little more or less forward input for the next 200 ms. The pilot keeps steering.

Extract the archive to a new folder. Use a fresh Python environment. I used Python 3.11 and PyTorch 2.6.0 on a CPU. The code has no other direct package imports.

    python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
    python learn.py

The script uses one CPU thread. It makes a new folder called fit with the weights, learning curve and report. For another run use a different folder, for example `python learn.py --out again`. To fail if any weight differs from my recorded run, add `--strict`. Different math libraries, machines and PyTorch versions can change the result.

## What to check

The 14,531 training examples come from 2,048 simulated starts with the guarded joint controller and seed 62. The 3,621 examples used for early stopping come from another 512 starts. There are many decisions per trajectory. I used all the training rows for fitting, with one randomly assigned sign per row. No final test races appear here.

On my stopping set, update 800 of 1,600 gave the lowest Huber loss. Always predicting the training mean for the requested sign had 30.32 ms mean absolute error. The network got 27.64 ms. Of 3,098 changes with a magnitude greater than 5 ms it got the sign right 2,327 times. A millisecond here is a unit of the short return. The return also includes a clearance cost and an exit speed term. Only a full race can tell you whether this saves a millisecond at the finish.

## What the files contain

* train.pt and stop.pt hold the logged decisions. `obs` has 80 columns. `plus` is 1 for an increase, 0 for a decrease. `target[:,0]` is the difference in return in seconds. `move` is the actual change after checking the command limits. The lane and time indices repeat across blocks.
* learn.py uses the model, optimizer, loss and checkpoint selection functions from tempo/command.py and tempo/fit.py in the full code archive. The extraction is in pulse/lesson.py. It starts with fresh weights.
* reference.pt is the selected state dictionary. It is read only after training finishes. record.json contains the original collection and training receipt. SHA256SUMS checks that the inputs stayed intact.

This example reruns the last learning step on recorded data for one pilot. The simulator, gate forecast, base policy and paired data generation are in the full experiment. Nothing controls a physical vehicle.
