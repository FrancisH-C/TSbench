import numpy as np
import pytest

from TSbench.metrics import get_bins, regression_to_classification

HALF_TICK = 0.005 / 2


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


def _classes(values, **kwargs):
    one_hot = regression_to_classification(np.asarray(values), **kwargs)
    assert np.all(one_hot.sum(axis=1) == 1)
    return list(one_hot.argmax(axis=1))


def test_default_bins_hold_a_half_tick_in_the_middle():
    moves = HALF_TICK * np.arange(-2, 3)  # -1 tick to +1 tick
    assert _classes(moves) == [0, 1, 1, 1, 2]


def test_default_bins_with_five_bins():
    moves = HALF_TICK * np.arange(-3, 4)
    assert _classes(moves, number_of_bins=5) == [0, 1, 2, 2, 2, 3, 4]


@pytest.mark.parametrize("number_of_bins", [2, 3, 4, 5, 6, 7])
def test_default_bins_are_symmetric(number_of_bins):
    moves = HALF_TICK * np.arange(1, 6)
    up = np.array(_classes(moves, number_of_bins=number_of_bins))
    down = np.array(_classes(-moves, number_of_bins=number_of_bins))
    assert list(up + down) == [number_of_bins - 1] * len(moves)


@pytest.mark.parametrize("number_of_bins", [3, 5, 7])
def test_default_bins_put_no_move_in_the_middle(number_of_bins):
    assert _classes([0.0], number_of_bins=number_of_bins) == [number_of_bins // 2]


@pytest.mark.parametrize("tick", [1e-4, 0.01, 1.0, 25.0])
@pytest.mark.parametrize("number_of_bins", [3, 4, 5])
def test_tick_scales_the_default_bins(tick, number_of_bins):
    moves = HALF_TICK * np.arange(-5, 6)
    assert _classes(
        moves * tick / 0.005, number_of_bins=number_of_bins, tick=tick
    ) == _classes(moves, number_of_bins=number_of_bins)


@pytest.mark.parametrize("tick", [0.0, -0.005, np.nan])
def test_tick_must_be_positive(tick):
    with pytest.raises(ValueError, match="tick must be positive"):
        regression_to_classification(np.array([0.0]), tick=tick)


def test_given_bins_set_the_number_of_bins():
    one_hot = regression_to_classification(
        np.array([-1.0, 0.0, 0.5, 2.0]),
        bins_value=np.array([0.0, 1.0]),
        number_of_bins=5,
    )
    assert one_hot.shape == (4, 3)
    assert list(one_hot.argmax(axis=1)) == [0, 0, 1, 2]  # 0.0 is on an edge
