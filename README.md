# Crazyflie Racing

I trained a Crazyflie to race through eight moving gates in MuJoCo. The controller predicts where each gate will be when the drone reaches it, then learns when to accelerate or brake.

https://github.com/user-attachments/assets/6f892532-33f6-4647-ac6b-f4f6d2d769cf

Same course, same controller. The first lap took 6.295 s with continuous vision. I switched the camera off for 1.6 s in the second lap, which took 7.025 s. The blue circle marks the predicted gate position at crossing. I synthesized the rotor sound from the four motor thrusts recorded in MuJoCo at 200 Hz.

[1080p video](Racing.mp4) · [Training code](docs/training.md#train-the-pace-network) · [Results](results/) · [Downloads](docs/training.md#downloads) · [Full release](https://github.com/Ehdunhackme/Crazyflie-Racing/releases/tag/v1.0.0)

## Run it

```sh
git clone https://github.com/Ehdunhackme/Crazyflie-Racing.git
cd Crazyflie-Racing
python -m http.server 8080 --bind 127.0.0.1
```

Open [the flight](http://127.0.0.1:8080/Flight.html), [compare two controllers](http://127.0.0.1:8080/Compare.html#t=3.7&against=old) or [replay a miss](http://127.0.0.1:8080/Miss.html#t=4.4&against=old). Pause at 3.7 seconds. The blue circle shows my forecast for gate five. The small image shows what the network sees.

For a new layout, [build the simulator](docs/training.md#fly-a-new-course) and run this from `lab/`.

```sh
python -m pulse.play --layout 101 --speed 2 --gap 1.6 --seed 62 --out race.html
```

## How it works

Every 100 ms a recurrent model forecasts the next two gates. I roll the drone forward through rigid-body dynamics, correct the proposed commands at the two crossings and execute the first one. A separate network decides whether to change forward tilt for 200 ms.

[![Flight controller and training paths](figures/architecture.png)](Architecture.svg)

I trained the actor with gradients through the flight model and a learned cost difference between paired MuJoCo flights. The split between learned gate motion and explicit flight dynamics comes from [DiffDreamer](https://arxiv.org/html/2610.31617v1). The [controller](lab/pulse/controller.py), [gate estimator](lab/refit/forecast.py) and [pace training loop](lab/pulse/fit.py) are in this checkout.

## Speed and reliability

I tested each controller on 2,048 unseen courses with five training seeds. The gates moved at up to 2 m/s. With continuous vision, my controller finished 10,238 of 10,240 starts. For the comparison below, I cut the camera for 1.6 s and matched starting states, wind and camera timing across all six controllers.

| Controller | Finishes / 10,240 | Time to finish 90% |
| --- | ---: | ---: |
| **Joint + pace (ours)** | 10,233 | 7.630 s |
| Previous controller | 10,237 | 7.825 s |
| BPTT + pace | 10,233 | 7.635 s |
| PPO + pace | 10,235 | 7.705 s |
| DreamerV3 residual | 9,770 | 8.500 s |
| MPC | 9,685 | 9.300 s |

On the 10,230 flights both versions finished, **Joint + pace** averaged 209 ms faster than my previous controller (95% bootstrap interval 184–233 ms). It finished 282 more races within eight seconds and four fewer overall. The 21 ms lead over BPTT + pace was inconclusive (95% interval from 8 ms slower to 53 ms faster).

All flights are simulated. MuJoCo supplies the vehicle state, a gate counter and labeled pixels. I score clearance with a 10 cm margin. The [Cyberwave export](cyberwave/PLAYGROUND.md) replays poses and has only been checked locally.

## Verify the results

With Python 3.11 or newer, run these from the repository root. They use the standard library and the included data.

```sh
cd lab
python -m pulse.audit
python -m pulse.audit_actions
python -m pulse.inspection
```

These commands recount 870,400 starts and 97 paired comparisons, check the action experiments and reconstruct the missed crossing. See the [test protocol](lab/pulse/RACING.md), [measurements for Tables I–V](results/), [figures](figures/), [training guide](docs/training.md) and [third-party notices](THIRD_PARTY.md).
