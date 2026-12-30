"""Scores of probabilistic forecasts.

A probabilistic forecast gives a distribution for each value rather than a
single number: a Gaussian distribution, given by its mean and its standard
deviation, such as the mean and the ``vol`` that GARCH models forecast; a
sample, such as simulated paths; quantiles; or a prediction interval. The
scores below are negatively oriented, smaller is better, and proper: in
expectation, the true distribution has the best score (Gneiting and Raftery,
2007).
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def crps_gaussian(y_true: np.ndarray, mean: np.ndarray, std: np.ndarray) -> float:
    """Continuous ranked probability score of Gaussian forecasts.

    The CRPS of a forecast distribution :math:`F` at the value :math:`y` is
    :math:`\\int (F(x) - 1\\{y \\le x\\})^2 dx`, in the units of the
    values. It reduces to the absolute error for a forecast without
    uncertainty. For :math:`N(\\mu, \\sigma^2)`, with
    :math:`z = (y - \\mu) / \\sigma`, it is
    :math:`\\sigma (z (2 \\Phi(z) - 1) + 2 \\varphi(z) - 1 / \\sqrt{\\pi})`.

    Args:
        y_true: The actual values.
        mean: The means of the forecasts, of the same shape.
        std: The standard deviations of the forecasts, positive, of the same
            shape.

    Returns:
        The mean CRPS.

    Raises:
        ValueError: If a standard deviation is not positive.

    """
    y_true, mean, std = _gaussian(y_true, mean, std)
    z = (y_true - mean) / std
    crps = std * (
        z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi)
    )
    return float(np.mean(crps))


def crps_ensemble(y_true: np.ndarray, samples: np.ndarray) -> float:
    """Continuous ranked probability score of forecasts given by samples.

    The CRPS of the empirical distribution of the sample of each value:
    :math:`E|X - y| - E|X - X'| / 2`, with :math:`X` and :math:`X'` drawn
    from the sample.

    Args:
        y_true: The actual values, of shape ``(n,)``.
        samples: The samples, of shape ``(n, k)``: ``k`` draws for each value.

    Returns:
        The mean CRPS.

    Raises:
        ValueError: If the shapes do not match.

    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or samples.shape[0] != len(y_true):
        raise ValueError(
            f"samples must have shape ({len(y_true)}, k), not {samples.shape}."
        )
    k = samples.shape[1]
    error = np.mean(np.abs(samples - y_true[:, None]), axis=1)
    # sum over pairs of |x_i - x_j| from the sorted sample, in O(k log k)
    ordered = np.sort(samples, axis=1)
    weights = 2 * np.arange(1, k + 1) - k - 1
    spread = 2 * (ordered @ weights) / k**2
    return float(np.mean(error - spread / 2))


def log_score_gaussian(
    y_true: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> float:
    """Logarithmic score of Gaussian forecasts.

    The negative logarithm of the density of the forecast at the actual
    value, :math:`-\\log \\varphi((y - \\mu) / \\sigma) + \\log \\sigma`.
    It penalizes values in the tails much more than the CRPS does.

    Args:
        y_true: The actual values.
        mean: The means of the forecasts, of the same shape.
        std: The standard deviations of the forecasts, positive, of the same
            shape.

    Returns:
        The mean logarithmic score.

    Raises:
        ValueError: If a standard deviation is not positive.

    """
    y_true, mean, std = _gaussian(y_true, mean, std)
    return float(-np.mean(stats.norm.logpdf(y_true, loc=mean, scale=std)))


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Pinball loss of a quantile forecast.

    For the level :math:`\\tau`, the loss is :math:`\\tau (y - q)` when the
    value :math:`y` is above the forecast quantile :math:`q`, and
    :math:`(1 - \\tau) (q - y)` otherwise. The true quantile minimizes its
    expectation. At level 0.5, it is half the absolute error.

    Args:
        y_true: The actual values.
        y_pred: The forecast quantiles, of the same shape.
        quantile: The level of the quantiles, between 0 and 1.

    Returns:
        The mean pinball loss.

    Raises:
        ValueError: If the level is not between 0 and 1.

    """
    if not 0 < quantile < 1:
        raise ValueError(f"quantile must be between 0 and 1, not {quantile!r}.")
    error = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.mean(np.maximum(quantile * error, (quantile - 1) * error)))


def interval_score(
    y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float
) -> float:
    """Interval score of central prediction intervals at level ``1 - alpha``.

    The width of the interval, plus ``2 / alpha`` times the distance of the
    value to the interval when it falls outside (Gneiting and Raftery, 2007):
    it rewards narrow intervals and penalizes values outside.

    Args:
        y_true: The actual values.
        lower: The lower bounds of the intervals, of the same shape.
        upper: The upper bounds of the intervals, of the same shape.
        alpha: One minus the level of the intervals, between 0 and 1: 0.1
            for 90% intervals.

    Returns:
        The mean interval score.

    Raises:
        ValueError: If ``alpha`` is not between 0 and 1, or a lower bound is
            above its upper bound.

    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1, not {alpha!r}.")
    y_true, lower, upper = _interval(y_true, lower, upper)
    score = (
        upper
        - lower
        + 2 / alpha * np.maximum(lower - y_true, 0)
        + 2 / alpha * np.maximum(y_true - upper, 0)
    )
    return float(np.mean(score))


def coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Share of the values inside their prediction intervals.

    For intervals at level ``1 - alpha``, it should be close to ``1 - alpha``.

    Args:
        y_true: The actual values.
        lower: The lower bounds of the intervals, of the same shape.
        upper: The upper bounds of the intervals, of the same shape.

    Returns:
        The share of the values inside their intervals, bounds included.

    Raises:
        ValueError: If a lower bound is above its upper bound.

    """
    y_true, lower, upper = _interval(y_true, lower, upper)
    return float(np.mean((lower <= y_true) & (y_true <= upper)))


def _gaussian(y_true, mean, std):
    """The arrays of a Gaussian forecast, once the deviations are checked."""
    std = np.asarray(std, dtype=float)
    if not np.all(std > 0):
        raise ValueError("The standard deviations must be positive.")
    return np.asarray(y_true, dtype=float), np.asarray(mean, dtype=float), std


def _interval(y_true, lower, upper):
    """The arrays of prediction intervals, once the bounds are checked."""
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if np.any(lower > upper):
        raise ValueError("A lower bound is above its upper bound.")
    return np.asarray(y_true, dtype=float), lower, upper
