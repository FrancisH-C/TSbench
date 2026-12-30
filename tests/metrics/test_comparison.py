"""Tests for the Diebold-Mariano test."""

import numpy as np
import pytest
from scipy import stats

from TSbench.metrics import (
    DieboldMarianoResult,
    diebold_mariano,
    loss_differential,
    pointwise_loss,
)

# Forecast errors, and the results of dm.test of the R package forecast 9.1.0
# on them (see test_matches_r).
E1 = np.array([
    0.42, -1.31, 0.77, 1.05, -0.28, 0.63, -0.94, 1.48,
    0.12, -0.55, 0.86, -1.12, 0.37, 0.71, -0.19, 1.24,
])
E2 = np.array([
    0.95, -0.47, 1.62, 0.33, -1.41, 0.18, -1.27, 0.89,
    1.36, -0.08, 0.51, -1.73, 1.11, -0.66, 0.92, 0.29,
])
R_RESULTS = [
    # dm.test(e1, e2)
    ({}, -0.861325603089916, 0.402617924363577),
    # dm.test(e1, e2, h = 3, power = 1, alternative = "less")
    (
        {"loss": "absolute", "h": 3, "alternative": "less"},
        -0.791927795155751, 0.220373733481845,
    ),
    # dm.test(e1, e2, h = 4, varestimator = "bartlett", alternative = "greater")
    (
        {"h": 4, "variance": "bartlett", "alternative": "greater"},
        -1.32090789163326, 0.896834987844413,
    ),
]


def _test(e1=E1, e2=E2, **kwargs):
    """The test on the forecast errors ``e1`` and ``e2``."""
    y_true = np.zeros(len(e1))
    return diebold_mariano(y_true, y_true - e1, y_true - e2, **kwargs)


class TestDieboldMariano:
    @pytest.mark.parametrize("kwargs, statistic, p_value", R_RESULTS)
    def test_matches_r(self, kwargs, statistic, p_value):
        result = _test(**kwargs)
        assert result.statistic == pytest.approx(statistic, rel=1e-12)
        assert result.p_value == pytest.approx(p_value, rel=1e-12)

    def test_negative_variance_proceeds_with_h_1_as_r_does(self):
        # dm.test(e1, e2, h = 2, power = 1) warns and proceeds with h = 1
        with pytest.warns(RuntimeWarning, match="proceeding with h = 1"):
            result = _test(loss="absolute", h=2)
        assert result.statistic == pytest.approx(-0.587867360771314, rel=1e-12)
        assert result.p_value == pytest.approx(0.565367397808218, rel=1e-12)
        assert result == _test(loss="absolute", h=1)

    def test_result(self):
        result = _test()
        assert isinstance(result, DieboldMarianoResult)
        assert result.n == len(E1)
        assert result.mean_difference == pytest.approx(np.mean(E1**2 - E2**2))

    def test_without_small_sample_correction(self):
        d = E1**2 - E2**2
        statistic = d.mean() / np.sqrt(d.var() / len(d))
        result = _test(small_sample=False)
        assert result.statistic == pytest.approx(statistic)
        assert result.p_value == pytest.approx(2 * stats.norm.sf(abs(statistic)))

    def test_swapping_the_forecasts_flips_the_statistic(self):
        result = _test(h=3, variance="bartlett")
        swapped = _test(E2, E1, h=3, variance="bartlett")
        assert swapped.statistic == pytest.approx(-result.statistic)
        assert swapped.p_value == pytest.approx(result.p_value)

    def test_one_sided_p_values(self):
        less = _test(alternative="less").p_value
        greater = _test(alternative="greater").p_value
        assert less + greater == pytest.approx(1)
        assert 2 * min(less, greater) == pytest.approx(_test().p_value)

    def test_a_custom_loss(self):
        def quartic(y_true, y_pred):
            return (y_true - y_pred) ** 4

        result = _test(loss=quartic)
        assert result.mean_difference == pytest.approx(np.mean(E1**4 - E2**4))

    def test_qlike_loss(self):
        y = np.array([1.0, 2.0, 0.5, 1.5, 0.8, 1.1])
        p1 = np.array([1.2, 1.5, 0.7, 1.4, 1.0, 0.9])
        p2 = np.array([0.6, 2.5, 0.4, 2.0, 0.5, 1.6])

        def qlike(pred):
            return y / pred - np.log(y / pred) - 1

        result = diebold_mariano(y, p1, p2, loss="qlike")
        assert result.mean_difference == pytest.approx(np.mean(qlike(p1) - qlike(p2)))
        assert result == diebold_mariano(
            y, p1, p2, loss=lambda y_true, y_pred: y_true / y_pred
            - np.log(y_true / y_pred) - 1
        )

    def test_qlike_loss_keeps_missing_values(self):
        loss = pointwise_loss([1.0, np.nan], [2.0, 1.0], "qlike")
        assert loss[0] == pytest.approx(0.5 - np.log(0.5) - 1)
        assert np.isnan(loss[1])
        with pytest.raises(ValueError, match="positive"):
            pointwise_loss([1.0, 0.0], [2.0, 1.0], "qlike")

    def test_missing_values_leave_out_their_time(self):
        e1 = E1.copy()
        e1[[2, 9]] = np.nan
        keep = ~np.isnan(e1)
        result = _test(e1)
        assert result.n == len(E1) - 2
        assert result == _test(E1[keep], E2[keep])

    def test_identical_forecasts(self):
        result = _test(E1, E1)
        assert result.mean_difference == 0
        assert np.isnan(result.statistic) and np.isnan(result.p_value)

    def test_size(self):
        """Equally accurate forecasts: the test rejects at its level."""
        rg = np.random.default_rng(12)
        errors = rg.standard_normal((2000, 2, 50))
        p_values = np.array([_test(e1, e2).p_value for e1, e2 in errors])
        assert np.mean(p_values < 0.05) == pytest.approx(0.05, abs=0.015)

    def test_power(self):
        """A forecast with twice the error is found less accurate."""
        rg = np.random.default_rng(13)
        errors = rg.standard_normal((200, 2, 50))
        p_values = np.array(
            [_test(e1, 2 * e2, alternative="less").p_value for e1, e2 in errors]
        )
        assert np.mean(p_values < 0.05) > 0.95

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"h": 0}, "h must be"),
            ({"h": 1.5}, "h must be"),
            ({"h": True}, "h must be"),
            ({"h": 16}, "smaller than the number of time points"),
            ({"alternative": "two.sided"}, "alternative"),
            ({"variance": "newey-west"}, "variance"),
            ({"loss": "quadratic"}, "loss"),
        ],
    )
    def test_invalid_arguments(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            _test(**kwargs)


class TestLossDifferential:
    def test_squared_and_absolute(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred_1 = np.array([1.5, 2.0, 1.0])
        y_pred_2 = np.array([1.0, 3.0, 4.0])
        np.testing.assert_allclose(
            loss_differential(y_true, y_pred_1, y_pred_2), [0.25, -1, 3]
        )
        np.testing.assert_allclose(
            loss_differential(y_true, y_pred_1, y_pred_2, "absolute"),
            [0.5, -1, 1],
        )

    def test_dimensions_average_their_losses(self):
        y_true = np.zeros((2, 2))
        y_pred_1 = np.array([[1.0, 3.0], [2.0, 0.0]])
        y_pred_2 = np.array([[0.0, 1.0], [1.0, 1.0]])
        np.testing.assert_allclose(
            loss_differential(y_true, y_pred_1, y_pred_2), [4.5, 1.0]
        )

    def test_shapes_must_match(self):
        with pytest.raises(ValueError, match="same shape"):
            loss_differential(np.zeros(3), np.zeros(3), np.zeros(4))
        with pytest.raises(ValueError, match="shape"):
            loss_differential(np.zeros((2, 2, 2)), np.zeros(8), np.zeros(8))
