import numpy as np
import pytest

from TSbench.metrics import get_bins


@pytest.mark.parametrize("number_of_bins", [3, 4, 40, 150])
def test_get_bins_gives_evenly_spaced_percentiles(number_of_bins):
    values = np.arange(1000.0)
    percentiles = [100 * k / number_of_bins for k in range(1, number_of_bins)]
    np.testing.assert_allclose(
        get_bins(values, number_of_bins), np.percentile(values, percentiles)
    )


@pytest.mark.parametrize("value", [-3.0, 0.0, 2.0, 5.0])
@pytest.mark.parametrize("number_of_bins", [3, 4, 6])
def test_get_bins_on_a_constant_series(value, number_of_bins):
    bins = get_bins(np.full(10, value), number_of_bins)

    assert len(bins) == number_of_bins - 1
    assert bins[0] == value
    assert np.all(np.diff(bins) > 0)


def test_get_bins_with_ties():
    values = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0])
    bins = get_bins(values, 4)

    assert len(bins) == 3
    assert np.all(np.diff(bins) > 0)
    assert bins[-1] == np.percentile(values, 75)
