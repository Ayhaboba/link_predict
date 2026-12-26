"""Causal quantitative upgrades for the LINK research pipeline.

Every public transform is written so that a value at date t uses only
observations dated t or earlier. Optional helpers are wired into the existing
CLI scripts behind flags whose defaults preserve the published experiments.
"""

from quant.causality import assert_prefix_equal, truncate_tail
from quant.cointegration import (
    engle_granger,
    ols_hedge_ratio,
    ou_half_life,
    rolling_spread_features,
    spread_trading_signals,
    tls_hedge_ratio,
)
from quant.degradation import monitor_degradation
from quant.kalman import local_linear_trend_tstat
from quant.labeling import (
    barrier_label_from_reason,
    binary_direction_target,
    precision_lift,
    triple_barrier_labels,
)
from quant.metrics import expanded_trade_metrics
from quant.models import fit_meta_labeler, fit_regularized_logistic, purged_training_mask
from quant.portfolio import combine_strategies
from quant.regime import (
    adx,
    apply_hysteresis,
    atr_percent,
    causal_rolling_percentile,
    kaufman_efficiency_ratio,
    lo_mackinlay_variance_ratio,
    percentile_regime,
)
from quant.sizing import position_fraction
from quant.validation import (
    markov_filter_benchmark,
    parameter_plateau,
    tail_truncation_check,
)

__all__ = [
    "adx",
    "apply_hysteresis",
    "assert_prefix_equal",
    "atr_percent",
    "barrier_label_from_reason",
    "binary_direction_target",
    "causal_rolling_percentile",
    "combine_strategies",
    "engle_granger",
    "expanded_trade_metrics",
    "fit_meta_labeler",
    "fit_regularized_logistic",
    "kaufman_efficiency_ratio",
    "local_linear_trend_tstat",
    "lo_mackinlay_variance_ratio",
    "markov_filter_benchmark",
    "monitor_degradation",
    "ols_hedge_ratio",
    "ou_half_life",
    "parameter_plateau",
    "percentile_regime",
    "position_fraction",
    "precision_lift",
    "purged_training_mask",
    "rolling_spread_features",
    "spread_trading_signals",
    "tail_truncation_check",
    "tls_hedge_ratio",
    "triple_barrier_labels",
    "truncate_tail",
]
