"""Rolling-window features (mean, standard deviation and slope) for each sensor.

rolling_stats_naive recalculates every window from scratch, so it takes O(n * w) time.
rolling_stats_fast uses running sums, so it takes O(n) time. Both give the same numbers
(bench.py compares them).
"""
import numpy as np
import pandas as pd

WINDOWS = (12, 48)


def rolling_stats_naive(x, w):
    x = np.asarray(x, dtype=float)
    n = len(x)
    mean = np.full(n, np.nan)
    std = np.full(n, np.nan)
    slope = np.full(n, np.nan)
    t = np.arange(w, dtype=float)
    for i in range(w - 1, n):
        window = x[i - w + 1:i + 1]
        mean[i] = window.mean()
        std[i] = window.std()
        slope[i] = np.polyfit(t, window, 1)[0]
    return mean, std, slope


def rolling_stats_fast(x, w):
    x = np.asarray(x, dtype=float)
    n = len(x)
    t = np.arange(n, dtype=float)
    zero = np.zeros(1)
    cx = np.concatenate([zero, np.cumsum(x)])
    cxx = np.concatenate([zero, np.cumsum(x * x)])
    ctx = np.concatenate([zero, np.cumsum(t * x)])
    ct = np.concatenate([zero, np.cumsum(t)])
    ctt = np.concatenate([zero, np.cumsum(t * t)])

    def window_sum(c):
        return c[w:] - c[:-w]  # sum over each window of length w, for windows ending at w-1 .. n-1

    sx, sxx, stx, st, stt = map(window_sum, (cx, cxx, ctx, ct, ctt))
    mean_w = sx / w
    var_w = np.maximum(sxx / w - mean_w ** 2, 0.0)
    slope_w = (w * stx - st * sx) / (w * stt - st ** 2)

    def pad(values):
        out = np.full(n, np.nan)
        out[w - 1:] = values
        return out

    return pad(mean_w), pad(np.sqrt(var_w)), pad(slope_w)


def build_features(data, sensors=("temp", "pressure_drop", "vibration"), windows=WINDOWS):
    """One row per engine-hour with rolling features. Windows only look BACKWARDS in time,
    so a row never uses information from its own future. Early hours without a full window are dropped."""
    parts = []
    for _, unit in data.groupby("unit", sort=True):
        unit = unit.sort_values("hour")
        columns = {"unit": unit["unit"].to_numpy(), "hour": unit["hour"].to_numpy(),
                   "load": unit["load"].to_numpy(), "label": unit["label"].to_numpy(),
                   "fails": unit["fails"].to_numpy()}
        for sensor in sensors:
            columns[sensor] = unit[sensor].to_numpy()
            for w in windows:
                mean, std, slope = rolling_stats_fast(unit[sensor], w)
                columns[f"{sensor}_mean_{w}"] = mean
                columns[f"{sensor}_std_{w}"] = std
                columns[f"{sensor}_slope_{w}"] = slope
        parts.append(pd.DataFrame(columns))
    features = pd.concat(parts, ignore_index=True)
    return features.dropna().reset_index(drop=True)


def feature_columns(features):
    return [c for c in features.columns if c not in ("unit", "hour", "label", "fails")]
