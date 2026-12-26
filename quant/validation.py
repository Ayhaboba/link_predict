"""Null benchmarks, tail-truncation checks and parameter-plateau selection."""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from quant.causality import assert_prefix_equal, truncate_tail


def _run_lengths(mask: np.ndarray) -> tuple[float, float]:
    if mask.size == 0:
        return np.nan, np.nan
    in_runs, out_runs = [], []
    current = bool(mask[0])
    length = 1
    for value in mask[1:]:
        flag = bool(value)
        if flag == current:
            length += 1
        else:
            (in_runs if current else out_runs).append(length)
            current = flag
            length = 1
    (in_runs if current else out_runs).append(length)
    mean_in = float(np.mean(in_runs)) if in_runs else np.nan
    mean_out = float(np.mean(out_runs)) if out_runs else np.nan
    return mean_in, mean_out


def filter_occupancy(binary_filter) -> dict[str, float]:
    mask = np.asarray(binary_filter, dtype=bool)
    mean_in, mean_out = _run_lengths(mask)
    return {
        "time_in_market": float(mask.mean()) if mask.size else np.nan,
        "mean_in_duration": mean_in,
        "mean_out_duration": mean_out,
        "n": int(mask.size),
    }


def markov_transitions_from_filter(binary_filter) -> dict[str, float]:
    """Two-state transition probabilities matching occupancy and mean durations."""
    stats = filter_occupancy(binary_filter)
    p_in = stats["time_in_market"]
    d_in = stats["mean_in_duration"]
    d_out = stats["mean_out_duration"]
    p_stay_in = 1 - 1 / d_in if np.isfinite(d_in) and d_in > 0 else 0.0
    p_stay_out = 1 - 1 / d_out if np.isfinite(d_out) and d_out > 0 else 0.0
    return {**stats, "p_stay_in": float(np.clip(p_stay_in, 0, 1)), "p_stay_out": float(np.clip(p_stay_out, 0, 1)),
            "p_in": p_in}


def generate_markov_filter(n: int, p_stay_in: float, p_stay_out: float, rng: np.random.Generator) -> np.ndarray:
    state = bool(rng.random() < 0.5)
    output = np.empty(n, dtype=bool)
    for i in range(n):
        output[i] = state
        stay = p_stay_in if state else p_stay_out
        if rng.random() > stay:
            state = not state
    return output


def _default_metric(binary_filter, returns) -> float:
    mask = np.asarray(binary_filter, dtype=bool)
    values = np.asarray(returns, dtype=float)
    selected = values[mask]
    if selected.size == 0:
        return 0.0
    return float(np.nanmean(selected))


def markov_filter_benchmark(
    candidate_filter,
    returns,
    *,
    n_trials: int = 1000,
    seed: int = 419,
    metric=_default_metric,
) -> dict:
    """Compare a candidate binary filter with 2-state Markov null filters.

    Each trial draws a filter with the candidate's time-in-market and average
    regime duration. The reported p-value is the share of null metrics at least
    as large as the candidate, with the usual +1 correction.
    """
    candidate = np.asarray(candidate_filter, dtype=bool)
    values = np.asarray(returns, dtype=float)
    if candidate.shape != values.shape:
        raise ValueError("candidate_filter and returns must have the same length")
    params = markov_transitions_from_filter(candidate)
    observed = float(metric(candidate, values))
    rng = np.random.default_rng(seed)
    null = np.empty(n_trials)
    for i in range(n_trials):
        draw = generate_markov_filter(len(candidate), params["p_stay_in"], params["p_stay_out"], rng)
        null[i] = metric(draw, values)
    percentile = float(np.mean(null < observed) + 0.5 * np.mean(null == observed))
    p_value = float((np.sum(null >= observed) + 1) / (n_trials + 1))
    return {
        "observed": observed,
        "percentile": percentile,
        "p_value": p_value,
        "n_trials": int(n_trials),
        "null_mean": float(np.mean(null)),
        "null_std": float(np.std(null, ddof=1)) if n_trials > 1 else np.nan,
        **params,
        "null_metrics": null,
    }


def tail_truncation_check(builder, data, cutoff, *, fields=None) -> dict:
    """Rebuild features on a truncated tail and compare the shared prefix."""
    full = builder(data)
    truncated = builder(truncate_tail(data, cutoff))
    if fields is not None:
        if isinstance(full, pd.DataFrame):
            full = full.loc[:, list(fields)]
            truncated = truncated.loc[:, list(fields)]
    assert_prefix_equal(full, truncated, cutoff)
    return {"cutoff": cutoff, "matched": True, "prefix_rows": int((full.index <= cutoff).sum())}


def evaluate_parameter_grid(objective, grid: dict[str, list]) -> pd.DataFrame:
    """Score every combination in a coarse Cartesian parameter grid."""
    names = list(grid)
    rows = []
    for values in product(*(grid[name] for name in names)):
        params = dict(zip(names, values))
        rows.append({**params, "metric": float(objective(params))})
    return pd.DataFrame(rows)


def perturbation_sensitivity(objective, center: dict, deltas: dict[str, list]) -> pd.DataFrame:
    """Evaluate one-at-a-time moves around a candidate parameter vector."""
    rows = [{"parameter": "center", "value": None, **center, "metric": float(objective(center))}]
    for name, moves in deltas.items():
        for move in moves:
            params = dict(center)
            params[name] = move
            rows.append({"parameter": name, "value": move, **params, "metric": float(objective(params))})
    return pd.DataFrame(rows)


def select_plateau_center(
    results: pd.DataFrame,
    *,
    metric: str = "metric",
    higher_is_better: bool = True,
    relative_tolerance: float = 0.05,
) -> dict:
    """Pick the centre of the near-best plateau instead of an isolated peak."""
    if results.empty:
        raise ValueError("Cannot select a plateau from an empty grid")
    scores = results[metric].to_numpy(dtype=float)
    best = np.nanmax(scores) if higher_is_better else np.nanmin(scores)
    if higher_is_better:
        threshold = best - abs(best) * relative_tolerance if best != 0 else best - relative_tolerance
        plateau = results.loc[results[metric].ge(threshold)]
    else:
        threshold = best + abs(best) * relative_tolerance if best != 0 else best + relative_tolerance
        plateau = results.loc[results[metric].le(threshold)]
    param_columns = [column for column in results.columns if column != metric]
    center = {}
    for column in param_columns:
        values = plateau[column]
        if pd.api.types.is_numeric_dtype(values):
            median = values.median()
            nearest = (values - median).abs().idxmin()
            center[column] = results.loc[nearest, column]
        else:
            center[column] = values.mode().iloc[0]
    chosen = plateau.copy()
    return {
        "center": center,
        "plateau_size": int(len(plateau)),
        "best_metric": float(best),
        "plateau_metric_median": float(plateau[metric].median()),
        "plateau": chosen,
    }


def parameter_plateau(objective, grid: dict[str, list], **kwargs) -> dict:
    """Grid evaluation, one-at-a-time sensitivity and plateau-centre selection."""
    scored = evaluate_parameter_grid(objective, grid)
    selection = select_plateau_center(scored, **kwargs)
    deltas = {name: values for name, values in grid.items()}
    sensitivity = perturbation_sensitivity(objective, selection["center"], deltas)
    return {"grid": scored, "sensitivity": sensitivity, **selection}
