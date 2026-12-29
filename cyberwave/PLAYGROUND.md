# Replay the race in Cyberwave

The flight and scores come from the local MuJoCo simulation. This is a kinematic replay of the lower median successful flight by time. The file includes the drone, the eight moving gates and its path. The orange segment is the part it flew during the 1.6 s blackout.

Course 652559464, policy seed 63, 7.025 s. The camera gap runs from 2.9 to 4.5 s.

## Local check

Unzip the outer archive. Keep `race-twin.zip` intact. Run `python playground.py` here with Python 3.11 or later. With no arguments it checks the data and opens no network connection. To watch without an account, open the standalone pace.html from the project folder.

## Open the scene

1. In a new empty environment, open the catalog. Use **Add asset** and **Upload a 3D file**. Select **URDF Package (ZIP)** and choose the inner `race-twin.zip`. It contains one robot description, relative meshes and the Crazyflow license. Keep it private.
2. Add the processed asset to the environment with its base fixed at the origin and no rotation. It includes a visual Crazyflie. A second drone isn’t needed. No hardware pairing is involved.
3. Focus the asset. At the default joint positions the drone and rings show the middle of the camera gap. The entire line is the flight over time. Each gate is only at its correct crossing position when the drone reaches it during replay.

## Move the gates and drone

In the editor, use Playground for this twin. Copy its twin UUID. In an isolated Python environment with the [Cyberwave SDK](https://pypi.org/project/cyberwave/0.7.8/) configured, run the following command with that UUID.

```sh
python playground.py --playground-twin YOUR_RACE_TWIN_UUID
```

This optional command updates the joints of that Playground twin. It queries the existing twin, selects Playground and checks for the 22 custom joints. The adapter has no hardware or cloud simulation option. Leave the editor open. The default plays at half speed using 20 poses per second of recorded time. Use `--rate 1` for real time or `--rate 0.25` to watch a turn. If updates lag, the player skips intermediate poses.

The log samples the drone and gates at 200 Hz. Six coordinates describe drone translation, yaw, pitch and roll. Each ring has two translation coordinates in its plane. Distances are in metres and angles in radians. The rotors are visual geometry. The links have placeholder inertias for import and no contact geometry. This asset does not train or run the policy.

I checked the URDF locally with MuJoCo and tested the adapter against a local joint recorder. I haven’t verified processing or playback on the hosted service. See [Cyberwave’s URDF guide](https://docs.cyberwave.com/robots/add-your-robot) and [Playground and simulation](https://docs.cyberwave.com/overview/features/simulation).
