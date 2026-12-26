"""Regularized logistic regression, meta-labeling and purged training masks."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from forecast_models import SEED
from quant.labeling import precision_lift


def purged_training_mask(target_dates: pd.Series, known_close: pd.Timestamp) -> pd.Series:
    """Keep only labels whose 20-day outcome is already known at ``known_close``."""
    dates = pd.Series(target_dates, copy=False)
    return dates.le(known_close)


def fit_regularized_logistic(
    x,
    y,
    *,
    penalty: str = "l2",
    C: float = 1.0,
    class_weight: str | None = "balanced",
):
    """Standardized L1/L2 logistic regression with optional balanced class weights."""
    if penalty not in {"l1", "l2"}:
        raise ValueError("penalty must be 'l1' or 'l2'")
    solver = "saga" if penalty == "l1" else "lbfgs"
    model = Pipeline([
        ("scale", StandardScaler()),
        ("logit", LogisticRegression(
            l1_ratio=1.0 if penalty == "l1" else 0.0, C=C, solver=solver,
            class_weight=class_weight, max_iter=2000, random_state=SEED,
        )),
    ])
    model.fit(np.asarray(x, dtype=float), np.asarray(y, dtype=int))
    return model


def predict_probability(model, x) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(np.asarray(x, dtype=float))[:, 1]
    scores = model.decision_function(np.asarray(x, dtype=float))
    return 1 / (1 + np.exp(-scores))


def meta_take_labels(primary_side, realized_return) -> np.ndarray:
    """Meta-label is 1 when following the primary side would have made money."""
    side = np.asarray(primary_side, dtype=float)
    realized = np.asarray(realized_return, dtype=float)
    return ((side * realized) > 0).astype(int)


def fit_meta_labeler(x, take_labels, *, method: str = "logistic", C: float = 1.0):
    """Second-layer filter that predicts whether to accept a primary signal."""
    y = np.asarray(take_labels, dtype=int)
    features = np.asarray(x, dtype=float)
    if method == "logistic":
        return fit_regularized_logistic(features, y, penalty="l2", C=C)
    if method == "l1_logistic":
        return fit_regularized_logistic(features, y, penalty="l1", C=C)
    if method == "l1_svm":
        model = Pipeline([
            ("scale", StandardScaler()),
            ("svm", LinearSVC(
                penalty="l1", dual=False, C=C, class_weight="balanced",
                max_iter=4000, random_state=SEED,
            )),
        ])
        model.fit(features, y)
        return model
    raise ValueError(f"Unknown meta-labeling method: {method}")


def evaluate_meta_filter(y_true, take_mask) -> dict[str, float]:
    """Precision of accepted signals versus the naive take-everything base rate."""
    truth = np.asarray(y_true, dtype=bool)
    taken = np.asarray(take_mask, dtype=bool)
    naive = precision_lift(truth, np.ones(len(truth), dtype=bool))
    filtered = precision_lift(truth, taken)
    return {
        "base_rate": naive["base_rate"],
        "naive_precision": naive["precision"],
        "filtered_precision": filtered["precision"],
        "precision_lift": filtered["precision_lift"],
        "n_taken": filtered["n_predicted"],
        "coverage": float(taken.mean()) if len(taken) else np.nan,
    }


def walk_forward_logistic(
    data: pd.DataFrame,
    fields: list[str],
    *,
    target_column: str = "actual_return_pct",
    target_dates: str = "target_date",
    penalty: str = "l2",
    C: float = 1.0,
    label_fn=None,
) -> pd.DataFrame:
    """Quarterly walk-forward logistic forecasts with the 20-day purge rule."""
    rows = []
    labels = data[target_column] if label_fn is None else label_fn(data)
    for quarter, test in data.groupby((data.index + pd.Timedelta(days=1)).to_period("Q")):
        known = test.index[0]
        train_mask = purged_training_mask(data[target_dates], known) & labels.notna()
        train = data.loc[train_mask]
        if train.empty or labels.loc[train.index].nunique() < 2:
            continue
        model = fit_regularized_logistic(train[fields], labels.loc[train.index].astype(int), penalty=penalty, C=C)
        probability = predict_probability(model, test[fields])
        rows.append(pd.DataFrame({
            "forecast_date": test.index,
            "quarter": str(quarter),
            "p_up": probability,
            "actual": labels.loc[test.index].to_numpy(),
            "n_train": len(train),
            "last_train_target": train[target_dates].max(),
        }))
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)
