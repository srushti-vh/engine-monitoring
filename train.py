"""Trains and compares three failure-warning methods on the simulated data.

The data is split by engine (not by hour), so test engines are never seen in training.
The alarm threshold is chosen on separate validation engines.
Methods: fixed limit on pressure drop, logistic regression, random forest.

Run: python train.py
"""
import json

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import build_features, feature_columns
from simulate import simulate

HORIZON = 48


def split_units(features, seed=0, fractions=(0.6, 0.2, 0.2)):
    """Split engine ids into train / validation / test, keeping the share of failing engines similar."""
    rng = np.random.default_rng(seed)
    status = features.groupby("unit")["fails"].first()
    groups = {"train": [], "val": [], "test": []}
    for flag in (0, 1):
        ids = rng.permutation(status[status == flag].index.to_numpy())
        a = int(len(ids) * fractions[0])
        b = a + int(len(ids) * fractions[1])
        groups["train"] += list(ids[:a])
        groups["val"] += list(ids[a:b])
        groups["test"] += list(ids[b:])
    return {name: sorted(int(i) for i in ids) for name, ids in groups.items()}


def best_threshold(y_true, scores):
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.argmax(f1)])


def engine_report(frame, alarms):
    """Per-engine view: did we warn before each failure, how early, and how noisy were healthy engines."""
    frame = frame.assign(alarm=alarms)
    failing = frame[frame["fails"] == 1].groupby("unit")
    caught, leads = 0, []
    for _, unit in failing:
        warn = unit[(unit["label"] == 1) & (unit["alarm"])]
        if len(warn):
            caught += 1
            leads.append(unit["hour"].max() - warn["hour"].min())
    healthy = frame[frame["fails"] == 0]
    return {
        "failing_engines": int(failing.ngroups),
        "caught": caught,
        "mean_lead_hours": float(np.mean(leads)) if leads else 0.0,
        "false_alarm_hours_per_30_days": float(healthy["alarm"].mean() * 720) if len(healthy) else 0.0,
    }


def main():
    features = build_features(simulate(horizon=HORIZON))
    columns = feature_columns(features)
    units = split_units(features)
    part = {name: features[features["unit"].isin(ids)] for name, ids in units.items()}
    print({name: f"{len(ids)} engines, {len(part[name]):,} hours" for name, ids in units.items()}, "\n")
    assert not set(units["train"]) & set(units["test"]), "train and test engines must not overlap"

    models = {
        "threshold": None,
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
        "forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced_subsample",
                                         n_jobs=-1, random_state=0),
    }
    results = {}
    print(f"{'model':<11}{'AUC':>6}{'prec':>7}{'recall':>8}{'F1':>6}{'caught':>10}{'lead(h)':>9}{'false/30d':>11}")
    for name, model in models.items():
        if model is None:
            score = {k: p["pressure_drop"].to_numpy() for k, p in part.items()}
        else:
            model.fit(part["train"][columns], part["train"]["label"])
            score = {k: model.predict_proba(p[columns])[:, 1] for k, p in part.items() if k != "train"}
        threshold = best_threshold(part["val"]["label"], score["val"])
        test = part["test"]
        alarms = score["test"] >= threshold
        y = test["label"].to_numpy()
        engines = engine_report(test, alarms)
        results[name] = {
            "roc_auc": float(roc_auc_score(y, score["test"])),
            "precision": float(precision_score(y, alarms, zero_division=0)),
            "recall": float(recall_score(y, alarms)),
            "f1": float(f1_score(y, alarms)),
            **engines,
        }
        r = results[name]
        print(f"{name:<11}{r['roc_auc']:>6.2f}{r['precision']:>7.2f}{r['recall']:>8.2f}{r['f1']:>6.2f}"
              f"{engines['caught']:>6}/{engines['failing_engines']:<3}{r['mean_lead_hours']:>8.1f}{r['false_alarm_hours_per_30_days']:>11.1f}")

    forest = models["forest"]
    top = sorted(zip(columns, forest.feature_importances_), key=lambda p: -p[1])[:5]
    print("\nTop random-forest features:", ", ".join(f"{n} ({v:.2f})" for n, v in top))
    results["top_features"] = [n for n, _ in top]
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
