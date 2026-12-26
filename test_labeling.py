"""Unit tests for volatility-normalized targets and triple-barrier labels."""

import numpy as np
import pandas as pd
import pytest

from link_trade_actions import simulate_exit
from quant.labeling import (
    barrier_label_from_reason,
    binary_direction_target,
    precision_lift,
    triple_barrier_labels,
)


def test_sign_target_matches_published_rule():
    returns = pd.Series([1.2, 0.0, -0.4, np.nan])
    labels = binary_direction_target(returns, mode="sign")
    assert labels.iloc[0]
    assert not labels.iloc[1]
    assert not labels.iloc[2]
    assert pd.isna(labels.iloc[3])


def test_vol_normalized_target_uses_k_times_volatility():
    returns = pd.Series([0.4, 0.4, 1.5])
    vol = pd.Series([2.0, 5.0, 2.0])
    labels = binary_direction_target(returns, vol, mode="vol_normalized", k=0.1)
    assert list(labels) == [True, False, True]


def test_precision_lift_over_base_rate():
    truth = [1, 1, 0, 0, 1]
    pred = [1, 0, 0, 0, 1]
    result = precision_lift(truth, pred)
    assert result["precision"] == 1.0
    assert result["base_rate"] == pytest.approx(0.6)
    assert result["precision_lift"] == pytest.approx(1 / 0.6)


@pytest.mark.parametrize(
    "reason, expected",
    [
        ("take", 1),
        ("take_gap", 1),
        ("stop", -1),
        ("stop_gap", -1),
        ("both_stop_first", -1),
        ("time", 0),
    ],
)
def test_barrier_label_from_simulate_exit_reasons(reason, expected):
    assert barrier_label_from_reason(reason) == expected


def test_triple_barrier_labels_follow_existing_exit_engine():
    dates = pd.date_range("2020-01-02", periods=20)
    path = pd.DataFrame({"open": 10.0, "high": 10.25, "low": 9.75, "close": 10.0}, index=dates)
    path.loc[dates[1], ["high", "low"]] = [12.5, 8.5]
    trade = simulate_exit(path, 1, 1, 2)
    labels = triple_barrier_labels(pd.Series([trade.reason, "time", "take"]))
    assert list(labels) == [-1, 0, 1]
