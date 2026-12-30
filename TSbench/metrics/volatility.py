"""Metrics for volatility forecasts."""

from __future__ import annotations

import numpy as np


def qlike(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """QLIKE loss of variance forecasts (Patton, 2011).

    The mean of ``y_true / y_pred - log(y_true / y_pred) - 1``, which is 0
    for a perfect forecast. With a noisy but unbiased proxy of the variance,
    such as squared returns, QLIKE ranks forecasts as the true variance
    would: it is robust to the noise of the proxy, as the MSE is, and it
    penalizes an underestimate of the variance more than an overestimate.

    Both arguments are variances. The ``vol`` feature of the GARCH models
    holds the conditional standard deviation: square it.

    Args:
        y_true: The variances, or a proxy of them, positive.
        y_pred: The forecast variances, positive, of the same shape.

    Returns:
        The QLIKE loss.

    Raises:
        ValueError: If a variance is not positive.

    """
    ratio = _variance_ratio(y_true, y_pred)
    return float(np.mean(ratio - np.log(ratio) - 1))


def qlike_std(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """QLIKE loss of standard deviation forecasts.

    `qlike` of the variances, the squares of the standard deviations: for
    the ``vol`` feature of the GARCH models, as in
    ``Output(metrics={"vol": [qlike_std]})``.

    Args:
        y_true: The standard deviations, or a proxy of them, positive.
        y_pred: The forecast standard deviations, positive, of the same shape.

    Returns:
        The QLIKE loss of the variances.

    Raises:
        ValueError: If a standard deviation is not positive.

    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    # squares would hide a negative standard deviation
    if np.any(y_true <= 0) or np.any(y_pred <= 0):
        raise ValueError("QLIKE needs positive standard deviations.")
    return qlike(y_true**2, y_pred**2)


def _variance_ratio(y_true, y_pred):
    """``y_true / y_pred``, once both are checked to be positive."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    # a missing value stays missing
    if np.any(y_true <= 0) or np.any(y_pred <= 0):
        raise ValueError("QLIKE needs positive variances and forecast variances.")
    return y_true / y_pred
