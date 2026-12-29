"""Tests that compare the accuracy of two forecasts."""

from __future__ import annotations

import warnings
from typing import Callable, NamedTuple, Union

import numpy as np
from scipy import stats

Loss = Union[str, Callable[[np.ndarray, np.ndarray], np.ndarray]]

LOSSES = {
    "squared": lambda y_true, y_pred: (y_true - y_pred) ** 2,
    "absolute": lambda y_true, y_pred: np.abs(y_true - y_pred),
}

ALTERNATIVES = ("two-sided", "less", "greater")

VARIANCES = ("acf", "bartlett")


class DieboldMarianoResult(NamedTuple):
    """Result of `diebold_mariano`."""

    statistic: float
    """The test statistic. Negative when the first forecast has the smaller
    loss."""
    p_value: float
    """The p-value of the statistic."""
    mean_difference: float
    """The mean loss of the first forecast minus that of the second, which is
    the mean of the loss differential."""
    n: int
    """The number of time points of the test."""


def loss_differential(
    y_true: np.ndarray,
    y_pred_1: np.ndarray,
    y_pred_2: np.ndarray,
    loss: Loss = "squared",
) -> np.ndarray:
    """Loss of the first forecast minus the loss of the second, at each time.

    Args:
        y_true: The actual values, of shape ``(n,)``, or ``(n, d)`` for ``d``
            dimensions.
        y_pred_1: The first forecast, of the same shape.
        y_pred_2: The second forecast, of the same shape.
        loss: ``"squared"`` (default), ``"absolute"``, or a function of
            ``(y_true, y_pred)`` that returns the loss of each value. With
            ``d`` dimensions, the loss at a time is the mean of the losses of
            its dimensions.

    Returns:
        np.ndarray: The loss differential, of shape ``(n,)``. It is NaN at a
        time where a value is missing.

    Raises:
        ValueError: If the shapes differ, or the loss is unknown.

    """
    y_true = _as_2d(y_true)
    y_pred_1 = _as_2d(y_pred_1)
    y_pred_2 = _as_2d(y_pred_2)
    if not y_true.shape == y_pred_1.shape == y_pred_2.shape:
        raise ValueError(
            "y_true, y_pred_1 and y_pred_2 must have the same shape, not "
            f"{y_true.shape}, {y_pred_1.shape} and {y_pred_2.shape}."
        )
    if isinstance(loss, str):
        if loss not in LOSSES:
            raise ValueError(
                f"loss must be one of {sorted(LOSSES)} or a function, not {loss!r}."
            )
        loss = LOSSES[loss]
    differential = np.asarray(loss(y_true, y_pred_1), dtype=float) - np.asarray(
        loss(y_true, y_pred_2), dtype=float
    )
    # a missing value at a time leaves out the whole time
    return differential.mean(axis=1)


def diebold_mariano(
    y_true: np.ndarray,
    y_pred_1: np.ndarray,
    y_pred_2: np.ndarray,
    loss: Loss = "squared",
    h: int = 1,
    alternative: str = "two-sided",
    small_sample: bool = True,
    variance: str = "acf",
) -> DieboldMarianoResult:
    """Diebold-Mariano test of equal accuracy of two forecasts.

    The null hypothesis is that the two forecasts are equally accurate: the
    loss differential ``d`` (see `loss_differential`) has mean zero. Its
    long-run variance is estimated from the autocovariances of ``d`` up to
    lag ``h - 1``, since the errors of forecasts ``h`` steps ahead are
    correlated up to that lag (Diebold and Mariano, 1995). With
    ``small_sample``, the statistic is corrected as in Harvey, Leybourne and
    Newbold (1997) and compared with a Student t distribution with ``n - 1``
    degrees of freedom, as ``dm.test`` of the R package forecast does;
    otherwise it is compared with a standard normal distribution.

    The test assumes that every forecast is made ``h`` steps ahead, as with a
    rolling origin. Forecasts of the steps ``1, ..., T`` from a single origin
    do not share a horizon.

    Args:
        y_true: The actual values, of shape ``(n,)``, or ``(n, d)`` for ``d``
            dimensions, in time order.
        y_pred_1: The first forecast, of the same shape.
        y_pred_2: The second forecast, of the same shape.
        loss: ``"squared"`` (default), ``"absolute"``, or a function of
            ``(y_true, y_pred)`` that returns the loss of each value.
        h: The forecast horizon, an integer from 1 to ``n - 1``. Default is 1.
        alternative: ``"two-sided"`` (default), ``"less"``, the alternative
            that the first forecast is more accurate, or ``"greater"``, that
            it is less accurate.
        small_sample: Use the correction of Harvey, Leybourne and Newbold
            (1997) and the t distribution. Default is True.
        variance: ``"acf"`` (default) weighs the autocovariances equally, as
            Diebold and Mariano (1995) do; ``"bartlett"`` weighs lag ``k`` by
            ``1 - k / h``, which keeps the variance positive. With ``"acf"``,
            if the variance is not positive, the test proceeds with ``h = 1``
            and warns.

    Returns:
        DieboldMarianoResult: The statistic, its p-value, the mean loss
        differential and the number of time points. Times where a value is
        missing are left out. When the loss differential is constant, the
        statistic and the p-value are NaN.

    Raises:
        ValueError: If an argument is invalid, or ``h`` is not smaller than
            the number of time points.

    """
    if alternative not in ALTERNATIVES:
        raise ValueError(
            f"alternative must be one of {ALTERNATIVES}, not {alternative!r}."
        )
    if variance not in VARIANCES:
        raise ValueError(f"variance must be one of {VARIANCES}, not {variance!r}.")
    if not isinstance(h, (int, np.integer)) or isinstance(h, bool) or h < 1:
        raise ValueError(f"h must be an integer >= 1, not {h!r}.")
    d = loss_differential(y_true, y_pred_1, y_pred_2, loss)
    d = d[~np.isnan(d)]
    n = len(d)
    if h >= n:
        raise ValueError(
            f"h must be smaller than the number of time points, {n}, not {h}."
        )
    mean_difference = float(d.mean())
    if np.all(d == d[0]):
        # no variance, not even one rounded from a constant
        return DieboldMarianoResult(np.nan, np.nan, mean_difference, n)
    centered = d - mean_difference
    autocovariances = np.array(
        [centered[k:] @ centered[: n - k] / n for k in range(h)]
    )
    weights = np.ones(h - 1)
    if variance == "bartlett":
        weights = 1 - np.arange(1, h) / h
    long_run_variance = autocovariances[0] + 2 * weights @ autocovariances[1:]
    if long_run_variance <= 0 and h > 1:
        warnings.warn(
            "The variance of the loss differential is not positive with "
            f"h = {h}: proceeding with h = 1. variance='bartlett' keeps it "
            "positive.",
            RuntimeWarning,
            stacklevel=2,
        )
        return diebold_mariano(
            y_true, y_pred_1, y_pred_2, loss, 1, alternative, small_sample,
            variance,
        )
    if long_run_variance <= 0:
        return DieboldMarianoResult(np.nan, np.nan, mean_difference, n)
    statistic = mean_difference / np.sqrt(long_run_variance / n)
    if small_sample:
        statistic *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
        distribution = stats.t(df=n - 1)
    else:
        distribution = stats.norm()
    if alternative == "two-sided":
        p_value = 2 * distribution.sf(abs(statistic))
    elif alternative == "less":
        p_value = distribution.cdf(statistic)
    else:
        p_value = distribution.sf(statistic)
    return DieboldMarianoResult(float(statistic), float(p_value), mean_difference, n)


def _as_2d(values: np.ndarray) -> np.ndarray:
    """``values`` as a float array of shape ``(n, d)``."""
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        return values[:, None]
    if values.ndim != 2:
        raise ValueError(
            f"Values must have shape (n,) or (n, d), not {values.shape}."
        )
    return values
