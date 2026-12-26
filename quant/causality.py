"""Tail-truncation helpers used by the automated look-ahead checks."""

from __future__ import annotations

import numpy as np
import pandas as pd


def truncate_tail(data, cutoff):
    """Drop every observation strictly after ``cutoff``."""
    if isinstance(data, (pd.Series, pd.DataFrame)):
        return data.loc[data.index <= cutoff].copy()
    raise TypeError("truncate_tail expects a Series or DataFrame indexed by time")


def _align_prefix(full, truncated, cutoff):
    if isinstance(full, pd.Series):
        left = full.loc[full.index <= cutoff]
        right = truncated.loc[truncated.index <= cutoff]
        return left, right
    if isinstance(full, pd.DataFrame):
        left = full.loc[full.index <= cutoff]
        right = truncated.loc[truncated.index <= cutoff]
        shared = [column for column in left.columns if column in right.columns]
        return left[shared], right[shared]
    raise TypeError("Prefix comparison expects a Series or DataFrame")


def assert_prefix_equal(full, truncated, cutoff, *, rtol: float = 0.0, atol: float = 0.0) -> None:
    """Require values dated on or before ``cutoff`` to match after a tail cut.

    Default tolerances are exact so the check is bit-for-bit on integer and
    identical floating reconstructions. Callers may loosen tolerances only for
    documented non-associative reductions.
    """
    left, right = _align_prefix(full, truncated, cutoff)
    if isinstance(left, pd.Series):
        if not left.index.equals(right.index):
            raise AssertionError("Truncated index differs from the full prefix")
        _assert_values(left.to_numpy(), right.to_numpy(), rtol, atol)
        return
    if not left.index.equals(right.index) or list(left.columns) != list(right.columns):
        raise AssertionError("Truncated frame axes differ from the full prefix")
    for column in left.columns:
        _assert_values(left[column].to_numpy(), right[column].to_numpy(), rtol, atol)


def _assert_values(left, right, rtol, atol) -> None:
    if left.dtype.kind in "iub" and right.dtype.kind in "iub" and rtol == 0 and atol == 0:
        if not np.array_equal(left, right):
            raise AssertionError("Integer prefix changed after tail truncation")
        return
    left_num = pd.to_numeric(pd.Series(left), errors="coerce").to_numpy()
    right_num = pd.to_numeric(pd.Series(right), errors="coerce").to_numpy()
    if left_num.shape != right_num.shape:
        raise AssertionError("Prefix length changed after tail truncation")
    both_nan = np.isnan(left_num) & np.isnan(right_num)
    if rtol == 0 and atol == 0:
        equal = (left_num == right_num) | both_nan
        if not bool(np.all(equal)):
            raise AssertionError("Floating prefix changed after tail truncation")
        return
    np.testing.assert_allclose(left_num, right_num, rtol=rtol, atol=atol, equal_nan=True)
