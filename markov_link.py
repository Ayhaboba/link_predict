"""Forecast LINK-only market regimes using a Markov chain and a Gaussian HMM."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp, ndtr
from threadpoolctl import threadpool_limits

from market_data import append_current_link_closes, load_link_prices

STATES = ("bear", "sideways", "bull")
WINDOW = 20
THRESHOLD_BPS = 500
HORIZONS = (1, 2, 3, 7, 28)
MODELS = ("markov", "hmm", "persistence", "frequency")
FEATURES = ["momentum_bps", "return_bps"]
ONE_DAY = pd.Timedelta(days=1)


def make_observations(
    closes: pd.Series,
    *,
    threshold_mode: str = "fixed",
    percentile_window: int = 365,
) -> pd.DataFrame:
    # The video defines momentum as a sum of the 20 simple daily returns.
    daily = closes.asfreq("D").pct_change(fill_method=None) * 10_000
    momentum = daily.rolling(WINDOW).sum()
    data = pd.DataFrame({"return_bps": daily, "momentum_bps": momentum}).dropna()
    if threshold_mode == "percentile":
        from quant.regime import percentile_regime

        coded = percentile_regime(data.momentum_bps, window=percentile_window)
        data["state"] = coded.map({-1: 0, 0: 1, 1: 2})
        return data.dropna(subset=["state"])
    if threshold_mode != "fixed":
        raise ValueError(f"Unknown threshold_mode: {threshold_mode}")
    data["state"] = np.select(
        [data.momentum_bps.le(-THRESHOLD_BPS + 1e-9), data.momentum_bps.ge(THRESHOLD_BPS - 1e-9)],
        [0, 2], default=1,
    )
    return data


def close_to_close_counts(data: pd.DataFrame):
    state = data.state.to_numpy()
    adjacent = np.diff(data.index.to_numpy(dtype="datetime64[D]")).astype(int) == 1
    previous, actual = state[:-1][adjacent], state[1:][adjacent]
    returns = data.return_bps.to_numpy()[1:][adjacent]
    counts = np.zeros((3, 3), dtype=int)
    np.add.at(counts, (previous, actual), 1)
    totals = np.bincount(previous, weights=returns, minlength=3)
    rising = np.bincount(previous, weights=returns > 0, minlength=3)
    return counts, totals, rising


def markov_matrix(counts: np.ndarray) -> np.ndarray:
    return (counts + 1) / (counts.sum(axis=1, keepdims=True) + 3)


def stationary(matrix: np.ndarray) -> np.ndarray:
    equations = matrix.T - np.eye(len(matrix))
    equations[-1] = 1
    target = np.zeros(len(matrix))
    target[-1] = 1
    return np.linalg.solve(equations, target)


def sequence_lengths(dates: pd.DatetimeIndex) -> list[int]:
    breaks = np.flatnonzero(np.diff(dates.to_numpy(dtype="datetime64[D]")).astype(int) != 1) + 1
    return np.diff(np.r_[0, breaks, len(dates)]).tolist()


@dataclass
class GaussianFilter:
    model: object
    center: np.ndarray
    scale: np.ndarray
    filtered: np.ndarray
    fit_date: pd.Timestamp

    @classmethod
    def fit(cls, history):
        from hmmlearn.hmm import GaussianHMM

        raw = history[FEATURES].to_numpy()
        center = raw.mean(axis=0)
        scale = np.maximum(raw.std(axis=0), 1e-8)
        observations = (raw - center) / scale
        lengths = sequence_lengths(history.index)
        model = GaussianHMM(
            n_components=3, covariance_type="diag", random_state=419,
            implementation="scaling", n_iter=150, tol=1e-3,
            transmat_prior=1.01, covars_prior=0.01,
        )
        with threadpool_limits(limits=1):
            model.fit(observations, lengths)
        # At the final observation there is no future data for the smoother to use.
        _, posterior = model.score_samples(observations[-lengths[-1]:])
        return cls(model, center, scale, posterior[-1], history.index[-1])

    def update(self, observation: np.ndarray, adjacent: bool):
        prior = self.filtered @ self.model.transmat_ if adjacent else self.model.startprob_
        x = (observation - self.center) / self.scale
        variance = np.diagonal(self.model.covars_, axis1=1, axis2=2)
        log_emission = -0.5 * (np.log(variance) + (x - self.model.means_)**2 / variance).sum(axis=1)
        log_weight = log_emission + np.log(np.maximum(prior, 1e-300))
        self.filtered = np.exp(log_weight - logsumexp(log_weight))

    def predict(self, horizon: int) -> tuple[np.ndarray, float, float]:
        hidden = self.filtered @ np.linalg.matrix_power(self.model.transmat_, horizon)
        means = self.model.means_ * self.scale + self.center
        std = np.sqrt(np.diagonal(self.model.covars_, axis1=1, axis2=2)) * self.scale
        low = ndtr((-THRESHOLD_BPS - means[:, 0]) / std[:, 0])
        high = ndtr((THRESHOLD_BPS - means[:, 0]) / std[:, 0])
        visible_bands = np.column_stack([low, high - low, 1 - high])
        return hidden @ visible_bands, float(hidden @ means[:, 1]), float(hidden @ ndtr(means[:, 1] / std[:, 1]))


def walk_forward(data: pd.DataFrame, test_start: pd.Timestamp):
    """Emit the forecast as of each completed close. Attach observations afterward."""
    forecast_origin = data.index.searchsorted(test_start - ONE_DAY)
    if forecast_origin < 365 or forecast_origin == len(data):
        raise ValueError("The test split needs at least 365 earlier observations")
    counts, totals, rising = close_to_close_counts(data.iloc[:forecast_origin])
    values = data[FEATURES].to_numpy()
    states = data.state.to_numpy()
    rows = []
    fitted = None
    fit_quarter = None
    latest = None
    for i in range(forecast_origin, len(data)):
        origin, state = data.index[i], states[i]
        target = origin + ONE_DAY
        adjacent = origin - data.index[i - 1] == ONE_DAY
        if adjacent:
            previous = states[i - 1]
            counts[previous, state] += 1
            totals[previous] += data.return_bps.iloc[i]
            rising[previous] += data.return_bps.iloc[i] > 0
        quarter = target.to_period("Q")
        if fit_quarter != quarter:
            fitted = GaussianFilter.fit(data.iloc[:i + 1])
            fit_quarter = quarter
        else:
            fitted.update(values[i], adjacent)
        matrix = markov_matrix(counts)
        base_counts = counts.sum(axis=0)
        n_state = counts[state].sum()
        forecasts = {
            "markov": (matrix[state], totals[state] / max(n_state, 1), (rising[state] + 1) / (n_state + 2)),
            "hmm": fitted.predict(1),
            "persistence": (np.eye(3)[state], np.nan, np.nan),
            "frequency": ((base_counts + 1) / (base_counts.sum() + 3), 0.0, 0.5),
        }
        for name, (prob, mean_return, prob_up) in forecasts.items():
            rows.append({
                "forecast_date_utc": origin, "target_date_utc": target, "model": name,
                "current_state": STATES[state], "current_20d_sum_pct": values[i, 0] / 100,
                "p_bear": prob[0], "p_sideways": prob[1], "p_bull": prob[2],
                "expected_daily_return_pct": mean_return / 100, "p_price_up": prob_up,
                "hmm_fit_date_utc": fitted.fit_date if name == "hmm" else pd.NaT,
            })
        if i == len(data) - 1:
            latest = {
                "forecast_date_utc": str(origin.date()), "target_date_utc": str(target.date()),
                "current_state": STATES[state], "current_20d_sum_pct": float(values[i, 0] / 100),
                "next_day": {
                    name: {"expected_daily_return_pct": mean_return / 100, "p_price_up": prob_up}
                    for name, (_, mean_return, prob_up) in forecasts.items()
                    if name in ("markov", "hmm")
                },
                "transition_counts": counts.tolist(), "transition_matrix": matrix.tolist(),
                "stationary_markov_bands": stationary(matrix).tolist(),
                "horizons": {
                    str(h): {
                        "markov": (np.linalg.matrix_power(matrix, h)[state]).tolist(),
                        "hmm": fitted.predict(h)[0].tolist(),
                    } for h in HORIZONS
                },
            }

    predictions = pd.DataFrame(rows)
    actual = data.rename(columns={"return_bps": "actual_return_pct", "state": "actual_state"})
    actual = actual[["actual_return_pct", "actual_state"]].copy()
    actual["actual_return_pct"] /= 100
    actual["actual_state"] = actual.actual_state.map(dict(enumerate(STATES)))
    predictions = predictions.merge(actual, how="left", left_on="target_date_utc", right_index=True)
    return predictions, latest


def evaluate(predictions: pd.DataFrame):
    scored = predictions.dropna(subset=["actual_state"]).copy()
    scored["quarter"] = scored.target_date_utc.dt.to_period("Q").astype(str)
    outputs = []
    for period, group in [("all", scored), *scored.groupby("quarter")]:
        for model in MODELS:
            frame = group.loc[group.model.eq(model)]
            probs = frame[["p_bear", "p_sideways", "p_bull"]].to_numpy()
            state = frame.actual_state.map(dict(zip(STATES, range(3)))).to_numpy()
            probs_up = frame.p_price_up.to_numpy()
            returns = frame.actual_return_pct.to_numpy()
            up = returns > 0
            error = frame.expected_daily_return_pct.to_numpy() - returns
            outputs.append({
                "period": period, "model": model, "days": len(frame),
                "regime_accuracy": (probs.argmax(axis=1) == state).mean(),
                "regime_brier": ((probs - np.eye(3)[state])**2).sum(axis=1).mean(),
                "price_up_brier": ((probs_up - up)**2).mean(),
                "price_up_accuracy": ((probs_up > .5) == up).mean() if np.isfinite(probs_up).all() else np.nan,
                "return_mae_pp": np.abs(error).mean(),
            })
    return pd.DataFrame(outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--output", type=Path, default=Path("results/markov"))
    parser.add_argument("--refresh", action="store_true", help="Fetch completed LINK closes after the bundled snapshot")
    parser.add_argument("--threshold-mode", choices=("fixed", "percentile"), default="fixed")
    parser.add_argument("--percentile-window", type=int, default=365)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    prices = load_link_prices(args.cache)
    if args.refresh:
        last_closed = pd.Timestamp.now(tz="UTC").normalize().tz_localize(None) - ONE_DAY
        prices = append_current_link_closes(prices, last_closed)
    anniversary = prices.index[0] + pd.DateOffset(years=2)
    test_start = anniversary.to_period("Q")
    if test_start.start_time < anniversary:
        test_start += 1
    predictions, latest = walk_forward(
        make_observations(prices, threshold_mode=args.threshold_mode, percentile_window=args.percentile_window),
        test_start.start_time,
    )
    scored = predictions.dropna(subset=["actual_state"])
    latest["backtest_start_utc"] = str(scored.target_date_utc.min().date())
    latest["backtest_end_utc"] = str(scored.target_date_utc.max().date())
    latest["backtest_days"] = int(scored.target_date_utc.nunique())
    metrics = evaluate(predictions)
    predictions.to_csv(args.output / "link-markov-predictions.csv", index=False, float_format="%.10g")
    metrics.to_csv(args.output / "link-markov-metrics.csv", index=False, float_format="%.10g")
    (args.output / "link-markov-latest.json").write_text(json.dumps(latest, indent=2) + "\n")
    from markov_report import render
    render(predictions, metrics, latest, args.output / "link-markov.html")
    print(metrics.loc[metrics.period.eq("all")].to_string(index=False), flush=True)
    print(f"Forecast after the {latest['forecast_date_utc']} UTC close is in {args.output}.", flush=True)


if __name__ == "__main__":
    main()
