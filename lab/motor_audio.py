"""Render the race soundtrack from the two 200 Hz MuJoCo thrust traces.

python motor_audio.py track.wav  # requires NumPy and SciPy
Both runs start in flight. The video cuts to lap two at 7.0 s.
This is procedural audio, not a microphone recording.
"""
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

FS = 48000
# Bitcraze Crazyflie 2.x bench test, total grams vs. average RPM.
# https://www.bitcraze.io/documentation/repository/crazyflie-firmware/master/functional-areas/pwm-to-thrust/
GRAMS = [0, 1.6, 4.8, 7.9, 10.9, 13.9, 17.3, 21, 24.4, 28.6, 32.8,
         37.3, 41.7, 46, 51.9, 57.9]
RPM = [0, 4485, 7570, 9374, 10885, 12277, 13522, 14691, 15924, 17174,
       18179, 19397, 20539, 21692, 22598, 23882]


def band(x, lo, hi):
    sos = butter(2, [lo, hi], fs=FS, btype="bandpass", output="sos")
    y = sosfilt(sos, x)
    return y / (y.std() + 1e-12)


def render(rows, duration):
    t = np.arange(round(FS * duration)) / FS
    ticks = rows[:, 0]
    assert np.allclose(np.diff(ticks), 0.005)
    # The time-zero sample precedes the first control update.
    forces = rows[:, 2:6].copy()
    forces[0] = forces[1]
    def interp(curve):
        return np.interp(t, ticks, curve)
    speed = interp(rows[:, 1])
    air = np.clip(speed / 7, 0, 1)
    mix = np.zeros((len(t), 2))
    # Use a common initial phase and noise history in the two matched laps.
    for motor, side in enumerate([1, -1, -1, 1]):
        rng = np.random.default_rng(20261228 + motor)
        def noise(lo, hi):
            return band(rng.standard_normal(len(t)), lo, hi)
        thrust = forces[:, motor]
        # The fixture measured four equally loaded motors. Convert each motor
        # to the equivalent four-motor load before looking up its shaft speed.
        freq = interp(np.interp(4000 * thrust / 9.81, GRAMS, RPM)) / 60
        load = interp(thrust) / 0.074
        # Mild independent speed jitter, blade imbalance, and turbulent inflow.
        jitter = np.random.default_rng(motor).standard_normal(180)
        jitter = np.interp(t, np.arange(180) / 20, jitter)
        phase = 2 * np.pi * np.cumsum(freq * (1 + 0.0018 * jitter)) / FS
        phase += 0.06 * noise(30, 220)
        tone = np.zeros_like(t)
        # Two blades per turn. Even harmonics dominate the shaft order.
        for k, gain in enumerate([0.28, 1, 0.19, 0.48, 0.14, 0.30, 0.10,
                                   0.19, 0.07, 0.12, 0.045, 0.07], 1):
            phi = np.random.default_rng(30 * motor + k).uniform(-np.pi, np.pi)
            tone += gain * np.sin(k * phase + phi)
        wash = (0.32 * noise(270, 950) + 0.26 * noise(950, 3300)
                + 0.14 * noise(3300, 8100))
        wave = load * (tone * (1 + 0.065 * noise(14, 120))
                       + wash * (1 + 0.23 * np.sin(2 * phase) + 0.36 * air))
        # Small stereo image for a chase camera. No stationary fly-by Doppler.
        for channel, ear in enumerate([-1, 1]):
            delay = 0 if ear == side else 2
            mix[delay:, channel] += wave[:len(t)-delay] * (1 + 0.09 * ear * side)
    for c in range(2):
        rng = np.random.default_rng(121 + c)
        wind = band(rng.standard_normal(len(t)), 75, 440)
        mix[:, c] += 0.48 * air**2 * wind
    # A few quiet floor/room reflections, then fade over the held finish frame.
    direct = mix.copy()
    for ms, gain in [(4.6, 0.12), (12.7, 0.07), (26.4, 0.043), (44, 0.021)]:
        delay = round(ms * FS / 1000)
        mix[delay:] += gain * direct[:-delay, ::-1]
    fade = np.minimum(np.clip(t / 0.055, 0, 1),
                      np.clip(1 - (t - ticks[-1]) / 0.57, 0, 1))
    return mix * np.sin(0.5 * np.pi * fade[:, None])**2


if __name__ == "__main__":
    trace = np.loadtxt(Path(__file__).with_name("motor_trace.csv"), delimiter=",", skiprows=1)
    laps = [render(trace[trace[:, 0] == i, 1:], seconds)
            for i, seconds in [(1, 7.0), (2, 7.8)]]
    stereo = np.concatenate(laps)
    stereo *= min(0.49 / np.abs(stereo).max(), 0.067 / stereo.std())
    wavfile.write(sys.argv[1], FS, (stereo * 32767).round().astype(np.int16))
