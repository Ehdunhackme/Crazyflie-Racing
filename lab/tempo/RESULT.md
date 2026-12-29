# A learned pulse saved 197 milliseconds on the pilot

I started with 933 matched examples. With the extra command set to zero the simulated branch exactly reproduced the original. The test included 220 decisions where the next 1.6 s overlapped the start of the blackout. I repeated the control check on a second layout block with the perturbation turned on. It never changed what the other simulation did.

I trained a 14,114-parameter network for 1,600 updates on 14,531 examples. These came from 2,048 starts, 148,893 original decisions and another 260,736 simulated decisions after perturbing the controller. A single pair changed whether the drone failed in the next 16 ticks. This is very little evidence about a failure cost.

On 3,621 examples from the 512 separate early-stop courses I picked update 800 by Huber loss. The network had 27.64 ms mean absolute error in the short return difference. A constant per sign had 30.32 ms. Among the 3,098 changes worth more than 5 ms, it got the direction right 2,327 times (75.1%). The two constants got 2,214 right (71.5%). A millisecond in this return can represent clearance and exit speed as well as elapsed time. These are checkpoint selection measurements. I used a separate set of races for the next comparison.

## Development flight check

One fit (62), six blocks of 128, a different course in every lane, the same 768 starts for each policy. A positive change in time means slower. A finish by 8 s uses every start as its denominator. A clearance below 10 cm includes any missed crossing.

| Pace | Gates / 6,144 | Finished | Mean finish | Change on shared finishes | By 8 s | Crossings under 10 cm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 6,144 | 768 | 7.154 s | | 731 | 0 |
| Always try to accelerate | 6,112 | 761 | 6.972 s | −179 ms on 761 | 736 | 10 |
| Learned | 6,144 | 768 | 6.957 s | −197 ms on 768 | 747 | 0 |

The learned controller went faster on 689 starts, slower on 69 and tied on ten. The median time change was −150 ms. The slowest relative change was +280 ms. It asked for more speed 7,327 times and less speed 662 times over 14,080 decisions where it could start a pulse. A request can be clipped. On the 128 starts at peak gate speed 2 m/s with a 1.6 s outage it saved a mean of 170 ms. These are ordinary development races, one block per condition. The original and the new controller already shared the same learned forecast, action projection, brake and finishing logic.

I kept this idea for a bigger test. My cutoff was a 30 ms saving with no loss of gates and at most three extra low-clearance crossings. Zero failures in 768 starts doesn't rule out rare misses. The always-positive pilot shows what happens if I remove the learned choice altogether. The earlier failure-selected steering study used different blocks.

## Reproduce

The single-worker training run took 503.43 s including collection. The flight check took 175.61 s. For training I used the fork of the simulator from branches and for scoring I used the unmodified simulator from refit. The old controller and all of its weights stayed fixed. The method and thresholds are in DESIGN.md. In a copy of the experiment tree use

    python -m tempo.check_flights

This checks the training inputs and results, including flight times recomputed from the 5 ms race clock. The short-clearance count includes all hits. The small flights.csv contains only the worst clearance of each run, so the all-hit check uses the block totals in screen.csv. For a fresh training run start without the development directory in a new copy of the code.

    python -m tempo.check
    python -m tempo.fit
    python -m tempo.screen
    python -m tempo.check_flights
