"""Makes simulated hourly sensor data for a fleet of engines.

The data is simulated, not real. Each engine has a daily load cycle and three sensors
(temperature, pressure drop, vibration). About half of the engines slowly degrade over their
last 5 days and then fail, and their record ends there. All engines also get short harmless
surges. label = 1 if the engine fails within the next 48 hours.

Run: python simulate.py   (writes sensors.csv)
"""
import numpy as np
import pandas as pd

SENSORS = ["temp", "pressure_drop", "vibration"]


def simulate(n_units=120, hours=24 * 45, failure_share=0.5, horizon=48, ramp_hours=120, seed=7):
    rng = np.random.default_rng(seed)
    frames = []
    for unit in range(n_units):
        t = np.arange(hours)
        phase = rng.uniform(0, 2 * np.pi)
        load = np.clip(0.6 + 0.25 * np.sin(2 * np.pi * t / 24 + phase) + rng.normal(0, 0.08, hours), 0.1, 1.0)

        fails = rng.random() < failure_share
        fail_hour = int(rng.integers(hours // 2, hours)) if fails else None
        ramp = np.zeros(hours)
        if fails:
            start = fail_hour - ramp_hours
            progress = np.clip((t - start) / ramp_hours, 0, 1)
            ramp = progress ** 1.5

        # Harmless disturbances (every engine, healthy or not): short surges that raise temperature and
        # pressure drop for a few hours. A good model must not treat these as degradation.
        surge = np.zeros(hours)
        for _ in range(rng.integers(2, 6)):
            s0 = int(rng.integers(0, hours - 8))
            surge[s0:s0 + int(rng.integers(3, 9))] = rng.uniform(0.5, 1.0)

        base_temp, base_dp = rng.normal(420, 10), rng.normal(8, 0.8)
        temp = base_temp + 90 * load + 15 * surge + ramp * rng.uniform(3, 12) + rng.normal(0, 5, hours)
        pressure_drop = base_dp * (0.7 + 0.6 * load) + 1.5 * surge + ramp * rng.uniform(1.0, 2.5) + rng.normal(0, 0.5, hours)
        vibration = 1.0 + 0.8 * load + 0.2 * surge + rng.normal(0, 0.12 * (1 + 0.8 * ramp), hours)

        frame = pd.DataFrame(
            {"unit": unit, "hour": t, "load": load, "temp": temp, "pressure_drop": pressure_drop, "vibration": vibration}
        )
        if fails:
            frame = frame[frame["hour"] <= fail_hour].copy()  # the record ends at failure
            hours_to_failure = fail_hour - frame["hour"]
            frame["label"] = ((hours_to_failure >= 0) & (hours_to_failure <= horizon)).astype(int)
        else:
            frame["label"] = 0
        frame["fails"] = int(fails)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    data = simulate()
    data.to_csv("sensors.csv", index=False)
    print(f"{len(data):,} rows, {data['unit'].nunique()} engines, {data.groupby('unit')['fails'].first().sum()} fail, "
          f"{data['label'].mean():.1%} of hours are in the 48h before a failure")
