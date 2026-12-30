"""Regression metrics."""

from __future__ import annotations

import numpy as np


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error."""
    return float(np.mean(np.abs(y_true - y_pred)))


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean squared error."""
    return float(np.mean((y_true - y_pred) ** 2))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute percentage error.

    Returns ``inf`` if any ``y_true`` value is zero.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)))


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric mean absolute percentage error.

    Uses the formula ``2 * |y_true - y_pred| / (|y_true| + |y_pred|)``.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true) + np.abs(y_pred)
    # Avoid division by zero when both are zero
    nonzero = denom != 0
    result = np.zeros_like(denom)
    result[nonzero] = 2.0 * np.abs(y_true[nonzero] - y_pred[nonzero]) / denom[nonzero]
    return float(np.mean(result))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R-squared (coefficient of determination)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def mase(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: np.ndarray,
    m: int = 1,
) -> float:
    """Mean absolute scaled error (Hyndman and Koehler, 2006).

    The mean absolute error of the forecast, divided by the mean absolute
    error in the training data of the naive forecast that repeats the value
    of ``m`` steps before: below 1, the forecast beats that naive forecast.
    Unlike the MAE, it does not depend on the scale of the series, and unlike
    the MAPE, it stays finite when the series is zero.

    Args:
        y_true: The actual values.
        y_pred: The forecast, of the same shape.
        y_train: The training data, in time order: of shape ``(n,)``, or
            ``(n, d)`` for ``d`` dimensions, whose naive errors are pooled.
        m: The period of the seasonal naive forecast. Default is 1, the
            naive forecast that repeats the last value.

    Returns:
        The MASE. It is ``inf`` when the training data are constant.

    Raises:
        ValueError: If ``m`` is not a positive integer smaller than the
            length of the training data.

    """
    y_train = np.asarray(y_train, dtype=float)
    if (
        not isinstance(m, (int, np.integer))
        or isinstance(m, bool)
        or not 1 <= m < len(y_train)
    ):
        raise ValueError(
            f"m must be an integer from 1 to {len(y_train) - 1}, the length "
            f"of the training data minus 1, not {m!r}."
        )
    scale = np.mean(np.abs(y_train[m:] - y_train[:-m]))
    error = np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float)))
    if scale == 0:
        return float("inf") if error > 0 else float("nan")
    return float(error / scale)
