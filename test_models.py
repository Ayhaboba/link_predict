"""Regularized logistic regression, meta-labeling and the 20-day purge."""

import numpy as np
import pandas as pd

from link_20d import HORIZON, training_rows
from quant.models import (
    evaluate_meta_filter,
    fit_meta_labeler,
    fit_regularized_logistic,
    meta_take_labels,
    predict_probability,
    purged_training_mask,
)


def test_purged_mask_matches_existing_training_rows():
    dates = pd.date_range("2020-01-01", periods=80)
    data = pd.DataFrame({
        "target_date": dates + pd.Timedelta(days=HORIZON),
        "actual_return_pct": np.linspace(-2, 2, 80),
    }, index=dates)
    cutoff = dates[50]
    mask = purged_training_mask(data.target_date, cutoff)
    train = training_rows(data, cutoff)
    pd.testing.assert_index_equal(data.index[mask & data.actual_return_pct.notna()], train.index)


def test_regularized_logistic_separates_a_linear_problem():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3))
    y = (x[:, 0] + 0.2 * rng.normal(size=200) > 0).astype(int)
    for penalty in ("l2", "l1"):
        model = fit_regularized_logistic(x, y, penalty=penalty)
        proba = predict_probability(model, x)
        assert ((proba > 0.5) == y).mean() > 0.8


def test_meta_labeler_beats_naive_base_rate_on_separable_filter():
    rng = np.random.default_rng(4)
    quality = rng.normal(size=240)
    side = np.where(rng.random(240) > 0.5, 1.0, -1.0)
    realized = np.where(quality > 0, side, -side) * 0.01
    labels = meta_take_labels(side, realized)
    x = np.column_stack([quality, side])
    model = fit_meta_labeler(x, labels, method="l1_svm")
    take = predict_probability(model, x) >= 0.5
    report = evaluate_meta_filter(labels, take)
    assert report["filtered_precision"] > report["base_rate"]
    logistic = fit_meta_labeler(x, labels, method="logistic")
    take_logit = predict_probability(logistic, x) >= 0.5
    assert evaluate_meta_filter(labels, take_logit)["filtered_precision"] >= report["base_rate"]
