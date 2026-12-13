import numpy as np
import pandas as pd
import pytest

from features import build_features, feature_columns, rolling_stats_fast, rolling_stats_naive
from simulate import simulate
from train import best_threshold, split_units


def test_fast_matches_naive_rolling_stats():
    x = np.random.default_rng(1).normal(size=300).cumsum()
    for w in (5, 12, 48):
        for slow, fast in zip(rolling_stats_naive(x, w), rolling_stats_fast(x, w)):
            assert np.allclose(slow[w - 1:], fast[w - 1:], atol=1e-6)
            assert np.isnan(fast[:w - 1]).all()


def test_slope_recovers_a_known_trend():
    x = 3.0 + 0.5 * np.arange(100)
    _, std, slope = rolling_stats_fast(x, 20)
    assert np.allclose(slope[19:], 0.5)
    assert np.allclose(std[19:], np.std(0.5 * np.arange(20)), atol=1e-6)


@pytest.fixture(scope="module")
def data():
    return simulate(n_units=40, seed=3)


def test_failing_engines_end_at_failure_and_label_the_last_48_hours(data):
    for _, unit in data[data["fails"] == 1].groupby("unit"):
        last = unit["hour"].max()
        assert unit.loc[unit["hour"] == last, "label"].iloc[0] == 1
        assert unit.loc[unit["hour"] < last - 48, "label"].eq(0).all()
    assert data.loc[data["fails"] == 0, "label"].eq(0).all()


def test_features_only_look_backwards(data):
    """Changing the future must not change a feature value at an earlier hour."""
    unit = data[data["unit"] == 0].copy()
    changed = unit.copy()
    changed.loc[changed["hour"] > 400, ["temp", "pressure_drop", "vibration"]] = 999.0
    a = build_features(unit)
    b = build_features(changed)
    cols = feature_columns(a)
    early = a["hour"] <= 400
    assert np.allclose(a.loc[early, cols].to_numpy(), b.loc[b["hour"] <= 400, cols].to_numpy())


def test_split_is_by_engine_with_no_overlap(data):
    features = build_features(data)
    units = split_units(features)
    ids = [set(v) for v in units.values()]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert set().union(*ids) == set(features["unit"])
    status = features.groupby("unit")["fails"].first()
    assert all(status[units[k]].sum() > 0 for k in units)  # every part has failing engines


def test_best_threshold_separates_clean_scores():
    y = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert 0.3 < best_threshold(y, scores) <= 0.8
