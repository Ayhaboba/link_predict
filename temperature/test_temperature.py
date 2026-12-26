"""Unit and causality checks for the RJTT temperature port."""

import unittest

import numpy as np
import pandas as pd

from temperature.causality import perturbation_check, truncation_check
from temperature.data import aggregate_daily, cloud_fraction, fahrenheit_to_celsius, normalize_observations, parse_tgroup
from temperature.features import ALL_FIELDS, build_features, causal_climatology
from temperature.metrics import diebold_mariano, score_predictions
from temperature.models import training_mask


def _toy_daily(n=420):
    dates = pd.date_range("2018-01-01", periods=n)
    season = 16 + 10 * np.sin(2 * np.pi * dates.dayofyear / 365.25)
    noise = np.sin(np.arange(n) / 6)
    tmax = season + noise
    return pd.DataFrame({
        "tmax": tmax,
        "tmin": tmax - 6,
        "tmean": tmax - 3,
        "n_obs": 24,
        "dewpoint_c": tmax - 8,
        "rh": 70.0,
        "wind_kt": 8.0,
        "gust_kt": 12.0,
        "pressure": 1013.0 + np.cos(np.arange(n) / 9),
        "cloud_cover": 0.4,
        "wind_sin": 0.0,
        "wind_cos": 1.0,
        "tgroup_tmax": tmax,
        "tgroup_tmin": tmax - 6,
    }, index=dates)


class TemperatureTests(unittest.TestCase):
    def test_unit_conversion_and_tgroup_parse(self):
        self.assertEqual(fahrenheit_to_celsius(pd.Series([32.0, 212.0])).tolist(), [0.0, 100.0])
        self.assertEqual(cloud_fraction("FEW"), 0.25)
        self.assertEqual(cloud_fraction("OVC"), 1.0)
        self.assertEqual(parse_tgroup("RJTT 010200Z T01780083"), (17.8, 8.3))
        missing = parse_tgroup("RJTT 010200Z 11/07")
        self.assertTrue(np.isnan(missing[0]) and np.isnan(missing[1]))

    def test_daily_aggregation_uses_celsius_and_max_gust(self):
        raw = pd.DataFrame({
            "valid": pd.to_datetime(["2020-01-01 00:00", "2020-01-01 12:00", "2020-01-02 00:00"]),
            "tmpf": [32.0, 50.0, 41.0],
            "dwpf": [32.0, 41.0, 32.0],
            "relh": [80.0, 70.0, 75.0],
            "drct": [0.0, 90.0, 180.0],
            "sknt": [5.0, 7.0, 6.0],
            "gust": [np.nan, 12.0, 9.0],
            "mslp": [1012.0, 1010.0, 1011.0],
            "skyc1": ["FEW", "BKN", "OVC"],
            "skyc2": [np.nan, np.nan, np.nan],
            "skyc3": [np.nan, np.nan, np.nan],
            "skyc4": [np.nan, np.nan, np.nan],
            "metar": ["T00000000", "T01000050", "T00500000"],
        })
        daily = aggregate_daily(normalize_observations(raw))
        self.assertEqual(daily.loc["2020-01-01", "tmax"], 10.0)
        self.assertEqual(daily.loc["2020-01-01", "gust_kt"], 12.0)
        self.assertEqual(daily.loc["2020-01-01", "n_obs"], 2)

    def test_climatology_uses_only_prior_years(self):
        dates = pd.date_range("2018-01-01", periods=800)
        tmax = pd.Series(np.arange(len(dates), dtype=float), index=dates)
        clim = causal_climatology(tmax)
        day = pd.Timestamp("2020-01-01")
        prior = tmax.loc[(tmax.index.dayofyear == 1) & (tmax.index.year < 2020)]
        self.assertEqual(clim.loc[day], prior.mean())

    def test_training_mask_blocks_unelapsed_horizon(self):
        features = build_features(_toy_daily(), 2, garch_min_obs=80, garch_refit_every=20)
        origin = features.index[200]
        mask = training_mask(features, origin)
        self.assertLessEqual(features.loc[mask, "target_date"].max(), origin)

    def test_feature_causality_for_both_horizons(self):
        daily = _toy_daily()
        cutoff = daily.index[300]
        origin = daily.index[280]
        for horizon in (1, 2):
            truncation_check(daily, horizon, cutoff, garch_min_obs=80, garch_refit_every=20)
            perturbation_check(daily, horizon, origin, garch_min_obs=80, garch_refit_every=20)
            features = build_features(daily, horizon, garch_min_obs=80, garch_refit_every=20)
            self.assertTrue(set(ALL_FIELDS).issubset(features.columns))

    def test_rounded_metrics_and_dm(self):
        actual = np.array([10.04, 11.06, 12.00])
        predicted = np.array([10.05, 11.04, 12.04])
        scores = score_predictions(actual, predicted)
        self.assertEqual(scores["n"], 3)
        self.assertGreater(scores["exact_0_1_pct"], 0)
        dm = diebold_mariano(actual, predicted, actual, lag=1)
        self.assertTrue(dm["n"] == 3 or np.isnan(dm["dm_stat"]))


if __name__ == "__main__":
    unittest.main()
