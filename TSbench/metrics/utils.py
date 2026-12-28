"""Metric utilities for converting between regression and classification."""

from __future__ import annotations

import numpy as np


def get_bins(values: np.ndarray, number_of_bins: int) -> np.ndarray:
    """Compute percentile-based bin edges for discretizing continuous values.

    The edges are the percentiles ``100 * k / number_of_bins``, so that every
    bin holds as many values.

    Args:
        values: 1-D array of continuous values.
        number_of_bins: Number of bins (edges returned = ``number_of_bins - 1``).

    Returns:
        Array of ``number_of_bins - 1`` strictly increasing bin edges.

    """
    percentiles = np.linspace(0, 100, number_of_bins + 1)[1:-1]
    bins_value = np.percentile(values, percentiles)
    # Ensure unique edges: a duplicate moves just above the edge before it
    for i in range(1, len(bins_value)):
        if bins_value[i] <= bins_value[i - 1]:
            bins_value[i] = np.nextafter(bins_value[i - 1], np.inf)
    return bins_value


def regression_to_classification(
    values: np.ndarray,
    bins_value: np.ndarray | None = None,
    number_of_bins: int = 3,
    tick: float = 0.005,
) -> np.ndarray:
    """Convert continuous values to one-hot encoded bin vectors.

    When ``bins_value`` is ``None``, the edges are multiples of a half-tick,
    symmetric around 0 (suitable for mid-price prediction). With an odd number of
    bins, the middle bin holds the moves of at most a half-tick, up or down:
    ``[-0.0026, 0.0026]`` for 3 bins and the default tick. With an even number, 0
    is an edge. A move of exactly a multiple of a half-tick falls in the bin on
    the side of 0.

    A value on an edge falls in the bin below it.

    Args:
        values: 1-D array of continuous values.
        bins_value: Pre-computed bin edges, or ``None`` for defaults.
        number_of_bins: Number of bins (used only when ``bins_value`` is ``None``).
        tick: Tick size, in the units of ``values``. Default is 0.005 (used only
            when ``bins_value`` is ``None``).

    Returns:
        Array of shape ``(len(values), number_of_bins)`` with one-hot encoding.

    Raises:
        ValueError: If ``bins_value`` is ``None`` and ``tick`` is not positive.

    """
    if bins_value is None:
        if not tick > 0:
            raise ValueError(f"The tick must be positive, not {tick}.")
        number_of_edges = number_of_bins - 1
        half_tick = tick / 2
        steps = np.arange(-(number_of_edges // 2), number_of_edges // 2 + 1)
        if number_of_edges % 2 == 0:
            steps = steps[steps != 0]
        # Move the edges away from 0 by a fiftieth of a tick, 10**-4 for the
        # default tick, so that a move of exactly a multiple of a half-tick, up to
        # rounding, falls in the bin on the side of 0.
        bins_value = steps * half_tick + np.sign(steps) * (tick / 50)
    else:
        number_of_bins = len(bins_value) + 1

    n = values.shape[0]
    bins = np.zeros([n, number_of_bins])
    for i in range(n):
        j = np.searchsorted(bins_value, values[i])
        bins[i][j] = 1
    return bins
