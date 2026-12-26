"""Markov-filter null, plateau selection and parameter sensitivity."""

import numpy as np
import pandas as pd

from quant.validation import (
    filter_occupancy,
    markov_filter_benchmark,
    parameter_plateau,
    select_plateau_center,
)


def test_markov_benchmark_matches_occupancy_and_ranks_a_perfect_filter():
    rng = np.random.default_rng(0)
    returns = rng.normal(0, 0.01, 250)
    candidate = returns > 0
    stats = filter_occupancy(candidate)
    assert 0.3 < stats["time_in_market"] < 0.7
    report = markov_filter_benchmark(candidate, returns, n_trials=200, seed=3)
    assert report["n_trials"] == 200
    assert report["percentile"] > 0.9
    assert report["p_value"] < 0.1
    assert abs(report["time_in_market"] - stats["time_in_market"]) < 1e-12


def test_plateau_center_prefers_a_flat_region_over_an_isolated_peak():
    grid = pd.DataFrame({
        "lookback": [5, 10, 15, 20, 25],
        "metric": [0.10, 0.40, 0.41, 0.40, 0.05],
    })
    chosen = select_plateau_center(grid, relative_tolerance=0.05)
    assert chosen["center"]["lookback"] == 15
    assert chosen["plateau_size"] == 3

    def objective(params):
        return -abs(params["x"] - 3) - 0.1 * abs(params["y"] - 2)

    report = parameter_plateau(objective, {"x": [1, 2, 3, 4], "y": [1, 2, 3]})
    assert report["center"]["x"] == 3
    assert "sensitivity" in report
