# Crazyflie Racing

I trained a simulated Crazyflie to fly through eight moving gates. For 1.6 seconds the camera goes black. The drone still has to turn toward where the next gate will be when it gets there.

[Race video](Race.mp4) · [Onboard view](Onboard.mp4) · [Training code](docs/training.md) · [Results](Results.csv) · [Checkpoints and data](https://github.com/Ehdunhackme/Crazyflie-Racing/releases/tag/v1.0.0)

[![A simulated Crazyflie approaching the predicted gate crossing](race.webp)](Race.mp4)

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

The gates moved sideways at up to 2 m/s. I matched the initial states, wind and blackout across 2,048 held-out courses and five fits per method. Each row has 10,240 starts.

| Controller | Finishes | Failures | Time to finish 90% |
| --- | ---: | ---: | ---: |
| Joint, Table IV | 10,237 | 3 | 7.825 s |
| Joint + learned pace | 10,233 | 7 | 7.630 s |

Learned pace saved **209 ms** on the 10,230 shared finishes (95% bootstrap interval 184–233 ms). It finished 282 more races by eight seconds and failed four more overall. Turning pace off cleared the most gates. The [full comparison](Results.csv) includes PPO, BPTT, MPC and a DreamerV3 residual policy.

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
