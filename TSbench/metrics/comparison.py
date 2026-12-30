"""Tests that compare the accuracy of forecasts."""

from __future__ import annotations

import warnings
from typing import Callable, NamedTuple, Optional, Union

import numpy as np
import pandas as pd
from scipy import stats

from TSbench.metrics.volatility import _variance_ratio

Loss = Union[str, Callable[[np.ndarray, np.ndarray], np.ndarray]]


def _qlike(y_true, y_pred):
    """QLIKE loss of each variance forecast (see `TSbench.metrics.qlike`)."""
    ratio = _variance_ratio(y_true, y_pred)
    return ratio - np.log(ratio) - 1


LOSSES = {
    "squared": lambda y_true, y_pred: (y_true - y_pred) ** 2,
    "absolute": lambda y_true, y_pred: np.abs(y_true - y_pred),
    "qlike": _qlike,
}

ALTERNATIVES = ("two-sided", "less", "greater")

VARIANCES = ("acf", "bartlett")

STATISTICS = ("range", "max")

BOOTSTRAPS = ("stationary", "circular", "moving block")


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


def pointwise_loss(
    y_true: np.ndarray, y_pred: np.ndarray, loss: Loss = "squared"
) -> np.ndarray:
    """Loss of a forecast at each time.

    Args:
        y_true: The actual values, of shape ``(n,)``, or ``(n, d)`` for ``d``
            dimensions.
        y_pred: The forecast, of the same shape.
        loss: ``"squared"`` (default), ``"absolute"``, ``"qlike"`` (of
            variances, see `TSbench.metrics.qlike`), or a function of
            ``(y_true, y_pred)`` that returns the loss of each value. With
            ``d`` dimensions, the loss at a time is the mean of the losses of
            its dimensions.

    Returns:
        np.ndarray: The loss, of shape ``(n,)``. It is NaN at a time where a
        value is missing.

    Raises:
        ValueError: If the shapes differ, or the loss is unknown.

    """
    y_true = _as_2d(y_true)
    y_pred = _as_2d(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            "y_true and y_pred must have the same shape, not "
            f"{y_true.shape} and {y_pred.shape}."
        )
    if isinstance(loss, str):
        if loss not in LOSSES:
            raise ValueError(
                f"loss must be one of {sorted(LOSSES)} or a function, not {loss!r}."
            )
        loss = LOSSES[loss]
    # a missing value at a time leaves out the whole time
    return np.asarray(loss(y_true, y_pred), dtype=float).mean(axis=1)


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
        loss: ``"squared"`` (default), ``"absolute"``, ``"qlike"`` (of
            variances, see `TSbench.metrics.qlike`), or a function of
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
    return pointwise_loss(y_true, y_pred_1, loss) - pointwise_loss(
        y_true, y_pred_2, loss
    )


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
        loss: ``"squared"`` (default), ``"absolute"``, ``"qlike"`` (of
            variances, see `TSbench.metrics.qlike`), or a function of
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
    if not _is_integer(h) or h < 1:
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


class ModelConfidenceSetResult(NamedTuple):
    """Result of `model_confidence_set`."""

    included: list
    """The models in the set at level ``alpha``: those whose p-value is at
    least ``alpha``, in the order of the losses."""
    p_values: pd.Series
    """The MCS p-value of every model, indexed by model, in the order in which
    the procedure eliminates them: the best models come last, with a p-value
    of 1."""


def model_confidence_set(
    losses: Union[np.ndarray, pd.DataFrame],
    alpha: float = 0.1,
    statistic: str = "range",
    reps: int = 1000,
    block_size: Optional[int] = None,
    bootstrap: str = "stationary",
    seed: Union[int, np.random.Generator, None] = None,
) -> ModelConfidenceSetResult:
    """Model confidence set of Hansen, Lunde and Nason (2011).

    The model confidence set (MCS) holds the best models with probability at
    least ``1 - alpha``. Starting from every model, the procedure tests the
    null hypothesis that the models of the set are equally accurate, and while
    it rejects, it eliminates the worst model. The MCS p-value of a model is
    the largest p-value of the tests up to its elimination: the set at level
    ``alpha`` holds the models whose p-value is at least ``alpha``.

    The variances of the mean losses, and the distribution of the statistic,
    come from a block bootstrap of the times, which keeps their dependence.
    The same bootstrap samples serve every step. The procedure is the one of
    ``arch.bootstrap.MCS`` of the Python package arch, and gives the same
    p-values from the same bootstrap samples.

    Args:
        losses: The losses of the models, of shape ``(n, m)``: one row per
            time, one column per model, with ``m >= 2``. The models are named
            after the columns of a DataFrame, and numbered from 0 otherwise.
        alpha: The level of the set, between 0 and 1. Default is 0.1.
        statistic: ``"range"`` (default), the statistic :math:`T_R`, the
            largest standardized difference between the mean losses of two
            models of the set, or ``"max"``, the statistic :math:`T_{max}`,
            the largest standardized difference between the mean loss of a
            model and the mean loss of the set.
        reps: The number of bootstrap samples. Default is 1000.
        block_size: The mean length of a block of the bootstrap, from 1 to
            ``n``. Default is ``int(sqrt(n))``.
        bootstrap: ``"stationary"`` (default), the stationary bootstrap of
            Politis and Romano (1994), with blocks of random length, or
            ``"circular"`` or ``"moving block"``, with blocks of length
            ``block_size``.
        seed: The seed of the bootstrap, or a ``numpy.random.Generator``.
            Default is None, a fresh seed.

    Returns:
        ModelConfidenceSetResult: The models in the set, and the MCS p-value
        of every model.

    Raises:
        ValueError: If an argument is invalid, or the losses are not finite.

    """
    if isinstance(losses, pd.DataFrame):
        names = list(losses.columns)
    else:
        names = None
    losses = np.asarray(losses, dtype=float)
    if losses.ndim != 2 or losses.shape[0] < 2 or losses.shape[1] < 2:
        raise ValueError(
            "losses must have shape (n, m), with at least 2 times and 2 "
            f"models, not {losses.shape}."
        )
    if not np.all(np.isfinite(losses)):
        raise ValueError("losses must be finite.")
    n, m = losses.shape
    if names is None:
        names = list(range(m))
    if not (isinstance(alpha, (float, int)) and 0 < alpha < 1):
        raise ValueError(f"alpha must be between 0 and 1, not {alpha!r}.")
    if statistic not in STATISTICS:
        raise ValueError(f"statistic must be one of {STATISTICS}, not {statistic!r}.")
    if not _is_integer(reps) or reps < 1:
        raise ValueError(f"reps must be an integer >= 1, not {reps!r}.")
    if block_size is None:
        block_size = int(np.sqrt(n))
    if not _is_integer(block_size) or not 1 <= block_size <= n:
        raise ValueError(
            f"block_size must be an integer from 1 to {n}, not {block_size!r}."
        )
    if bootstrap not in BOOTSTRAPS:
        raise ValueError(f"bootstrap must be one of {BOOTSTRAPS}, not {bootstrap!r}.")
    rg = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)

    indices = _bootstrap_indices(n, reps, block_size, bootstrap, rg)
    eliminated = _model_confidence_set(losses, indices, statistic)
    p_values = pd.Series(
        np.maximum.accumulate([p for _, p in eliminated]),
        index=pd.Index([names[i] for i, _ in eliminated], name="model"),
        name="p_value",
    )
    included = [name for name in names if p_values[name] >= alpha]
    return ModelConfidenceSetResult(included, p_values)


def _model_confidence_set(losses, indices, statistic):
    """The steps of the model confidence set, from bootstrap samples.

    Args:
        losses (np.ndarray): The losses, of shape ``(n, m)``.
        indices (np.ndarray): The times of each bootstrap sample, of shape
            ``(reps, n)``.
        statistic (str): ``"range"`` or ``"max"``.

    Returns:
        list: ``(model, p-value)`` in the order of elimination, with the
        p-value of the test that eliminates the model, not yet the MCS
        p-value. The last models get a p-value of 1.

    """
    n, m = losses.shape
    reps = indices.shape[0]
    # the mean of a bootstrap sample weighs each time by how often it is drawn
    counts = np.zeros((reps, n))
    np.add.at(counts, (np.arange(reps)[:, None], indices), 1)
    mean_losses = losses.mean(axis=0)
    bootstrap_means = counts @ losses / n
    included = np.ones(m, dtype=bool)
    eliminated = []
    if statistic == "range":
        differences = mean_losses[:, None] - mean_losses[None, :]
        bootstrap_differences = (
            bootstrap_means[:, :, None] - bootstrap_means[:, None, :] - differences
        )
        variances = (bootstrap_differences**2).mean(axis=0)
        # a model against itself
        variances += np.eye(m)
        with np.errstate(divide="ignore", invalid="ignore"):
            standardized = differences / np.sqrt(variances)
            bootstrap_standardized = bootstrap_differences / np.sqrt(variances)
        # a loss differential that is constant has no variance
        standardized[(variances == 0) & (differences == 0)] = 0
        bootstrap_standardized[:, variances == 0] = 0
        while included.sum() > 1:
            models = np.flatnonzero(included)
            pairs = standardized[np.ix_(models, models)]
            test_statistic = pairs.max()
            bootstrap_statistics = bootstrap_standardized[
                :, models[:, None], models[None, :]
            ].max(axis=(1, 2))
            p_value = _p_value(test_statistic, bootstrap_statistics)
            # the worse model of the pair, the first one of a tie
            worst = models[np.argwhere(pairs == test_statistic)[0, 0]]
            eliminated.append((int(worst), p_value))
            included[worst] = False
    else:
        bootstrap_errors = bootstrap_means - mean_losses
        while included.sum() > 1:
            models = np.flatnonzero(included)
            errors = bootstrap_errors[:, models]
            errors = errors - errors.mean(axis=1, keepdims=True)
            deviations = np.sqrt((errors**2).mean(axis=0))
            if np.any(deviations <= 0):
                warnings.warn(
                    "The bootstrap variance of the mean loss of a model "
                    "relative to the set is zero: the losses are too few, or "
                    "two models have the same losses.",
                    RuntimeWarning,
                    stacklevel=3,
                )
                deviations[deviations <= 0] = np.finfo(float).eps
            relative = mean_losses[models] - mean_losses[models].mean()
            standardized = relative / deviations
            test_statistic = standardized.max()
            bootstrap_statistics = (errors / deviations).max(axis=1)
            p_value = _p_value(test_statistic, bootstrap_statistics)
            # every model with the largest statistic
            for worst in models[standardized == test_statistic]:
                eliminated.append((int(worst), p_value))
                included[worst] = False
    eliminated.extend((int(model), 1.0) for model in np.flatnonzero(included))
    return eliminated


def _p_value(test_statistic, bootstrap_statistics):
    """Share of the bootstrap statistics larger than the test statistic.

    A test statistic of zero means that the mean losses of the models of the
    set are equal: the p-value is 1, even if the bootstrap statistics are zero
    too, as they are when the models have the same losses.
    """
    if test_statistic <= 0:
        return 1.0
    return float((test_statistic < bootstrap_statistics).mean())


def _bootstrap_indices(n, reps, block_size, bootstrap, rg):
    """The times of ``reps`` block bootstrap samples of ``n`` times.

    Returns:
        np.ndarray: Of shape ``(reps, n)``.

    """
    if bootstrap == "stationary":
        # a block starts at each time with probability 1 / block_size, at a
        # random time, and continues with the following times, circularly
        starts = rg.integers(0, n, size=(reps, n))
        new_block = rg.random((reps, n)) < 1 / block_size
        new_block[:, 0] = True
        times = np.arange(n)
        block_start = np.maximum.accumulate(np.where(new_block, times, 0), axis=1)
        rows = np.arange(reps)[:, None]
        return (starts[rows, block_start] + times - block_start) % n
    blocks = -(-n // block_size)
    offsets = np.arange(block_size)
    if bootstrap == "circular":
        starts = rg.integers(0, n, size=(reps, blocks))
        indices = (starts[:, :, None] + offsets) % n
    else:
        starts = rg.integers(0, n - block_size + 1, size=(reps, blocks))
        indices = starts[:, :, None] + offsets
    return indices.reshape(reps, -1)[:, :n]


def _is_integer(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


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
