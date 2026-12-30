"""Tests for the scores of probabilistic forecasts, QLIKE and MASE."""

import numpy as np
import pytest

from TSbench.metrics import (
    coverage,
    crps_ensemble,
    crps_gaussian,
    interval_score,
    log_score_gaussian,
    mae,
    mase,
    pinball_loss,
    qlike,
)

# Forecasts, and the scores that the R packages scoringRules 1.1.3 and
# forecast 9.1.0 give them (see the R expressions in the comments).
Y = np.array([0.3, -1.2, 2.1, 0.0, -0.4, 1.7, -2.5, 0.8])
MU = np.array([0.1, -0.5, 1.0, 0.2, 0.0, 0.9, -1.0, 0.5])
SD = np.array([0.5, 1.0, 1.5, 0.8, 0.3, 2.0, 1.2, 0.7])
SAMPLES = MU[:, None] + np.outer(SD, [-1.1, -0.4, 0.0, 0.3, 0.9])
TRAIN = np.array(
    [10.2, 11.5, 9.8, 12.1, 13.0, 11.7, 12.9, 14.2, 13.1, 15.0, 14.4, 16.1]
)
TEST = np.array([15.2, 17.0, 16.4])


class TestAgainstR:
    def test_crps_gaussian(self):
        # mean(crps_norm(y, mu, sd))
        assert crps_gaussian(Y, MU, SD) == pytest.approx(0.430429040580031, rel=1e-12)

    def test_crps_ensemble(self):
        # mean(crps_sample(y, samples))
        assert crps_ensemble(Y, SAMPLES) == pytest.approx(0.436, rel=1e-12)

    def test_log_score_gaussian(self):
        # mean(logs_norm(y, mu, sd))
        assert log_score_gaussian(Y, MU, SD) == pytest.approx(
            1.07782726792903, rel=1e-12
        )

    def test_pinball_loss(self):
        # mean(qs_quantiles(y, mu + 1.28 * sd, 0.9))
        assert pinball_loss(Y, MU + 1.28 * SD, 0.9) == pytest.approx(0.133, rel=1e-12)

    def test_interval_score(self):
        # mean(ints_quantiles(y, mu - 1.28 * sd, mu + 1.28 * sd, 0.8))
        assert interval_score(Y, MU - 1.28 * SD, MU + 1.28 * SD, 0.2) == pytest.approx(
            2.58, rel=1e-12
        )

    def test_mase(self):
        # accuracy(naive(ts(train), h = 3), test)["Test set", "MASE"]
        assert mase(TEST, np.full(3, TRAIN[-1]), TRAIN) == pytest.approx(
            0.503267973856209, rel=1e-12
        )

    def test_seasonal_mase(self):
        # accuracy(snaive(ts(train, frequency = 4), h = 3), test, d = 0,
        #          D = 1)["Test set", "MASE"]
        assert mase(TEST, TRAIN[-4:-1], TRAIN, m=4) == pytest.approx(
            1.08444444444444, rel=1e-12
        )


class TestCRPS:
    def test_a_sure_forecast_has_the_absolute_error(self):
        assert crps_ensemble(Y, np.repeat(MU[:, None], 3, axis=1)) == pytest.approx(
            mae(Y, MU)
        )
        assert crps_gaussian(Y, MU, np.full_like(SD, 1e-9)) == pytest.approx(
            mae(Y, MU), abs=1e-8
        )

    def test_a_large_sample_tends_to_the_gaussian_crps(self):
        rg = np.random.default_rng(0)
        samples = MU[:, None] + SD[:, None] * rg.standard_normal((len(Y), 20000))
        assert crps_ensemble(Y, samples) == pytest.approx(
            crps_gaussian(Y, MU, SD), rel=0.01
        )

    def test_the_spread_term_matches_its_definition(self):
        rg = np.random.default_rng(1)
        samples = rg.standard_normal((4, 7))
        y = rg.standard_normal(4)
        expected = np.mean([
            np.mean(np.abs(x - v)) - np.mean(np.abs(x[:, None] - x[None, :])) / 2
            for x, v in zip(samples, y, strict=True)
        ])
        assert crps_ensemble(y, samples) == pytest.approx(expected)

    def test_the_true_distribution_scores_best(self):
        rg = np.random.default_rng(2)
        y = rg.normal(0, 1, 20000)
        ones = np.ones_like(y)
        best = crps_gaussian(y, 0 * ones, ones)
        assert best < crps_gaussian(y, 0 * ones, 2 * ones)
        assert best < crps_gaussian(y, 0 * ones, 0.5 * ones)
        assert best < crps_gaussian(y, 0.3 * ones, ones)

    def test_samples_must_match_the_values(self):
        with pytest.raises(ValueError, match="shape"):
            crps_ensemble(Y, SAMPLES[:-1])


class TestLogScore:
    def test_standard_normal_at_zero(self):
        assert log_score_gaussian([0.0], [0.0], [1.0]) == pytest.approx(
            0.5 * np.log(2 * np.pi)
        )

    @pytest.mark.parametrize("score", [crps_gaussian, log_score_gaussian])
    def test_deviations_must_be_positive(self, score):
        with pytest.raises(ValueError, match="positive"):
            score(Y, MU, np.zeros_like(SD))


class TestQuantilesAndIntervals:
    def test_pinball_loss_at_the_median_is_half_the_absolute_error(self):
        assert pinball_loss(Y, MU, 0.5) == pytest.approx(mae(Y, MU) / 2)

    def test_pinball_loss_weighs_each_side(self):
        assert pinball_loss([1.0], [0.0], 0.9) == pytest.approx(0.9)
        assert pinball_loss([0.0], [1.0], 0.9) == pytest.approx(0.1)

    def test_interval_score(self):
        # width 2, plus 2 / 0.1 times the distance to the interval
        assert interval_score([0.0, 2.0, -1.5], [-1] * 3, [1] * 3, 0.1) == (
            pytest.approx((2 + 2 + 20 + 2 + 10) / 3)
        )

    def test_coverage(self):
        assert coverage([0.0, 1.0, 2.0, -1.5], [-1] * 4, [1] * 4) == 0.5

    @pytest.mark.parametrize("value", [0, 1, -0.1])
    def test_levels_must_be_between_0_and_1(self, value):
        with pytest.raises(ValueError, match="between 0 and 1"):
            pinball_loss(Y, MU, value)
        with pytest.raises(ValueError, match="between 0 and 1"):
            interval_score(Y, MU - 1, MU + 1, value)

    def test_bounds_must_be_ordered(self):
        with pytest.raises(ValueError, match="lower bound"):
            coverage(Y, MU + 1, MU - 1)


class TestQLIKE:
    def test_known_value(self):
        # ratios 2 and 1/2
        expected = ((2 - np.log(2) - 1) + (0.5 - np.log(0.5) - 1)) / 2
        assert qlike([2.0, 1.0], [1.0, 2.0]) == pytest.approx(expected)

    def test_a_perfect_forecast_has_no_loss(self):
        assert qlike([0.5, 2.0], [0.5, 2.0]) == 0

    def test_an_underestimate_costs_more_than_an_overestimate(self):
        assert qlike([1.0], [0.5]) > qlike([1.0], [2.0])

    def test_the_true_variance_minimizes_the_expected_loss_of_a_proxy(self):
        """With squared returns as a proxy, the true variance scores best."""
        rg = np.random.default_rng(3)
        variance = rg.uniform(0.5, 2.0, 50000)
        proxy = variance * rg.standard_normal(50000) ** 2
        best = qlike(proxy, variance)
        assert best < qlike(proxy, 1.2 * variance)
        assert best < qlike(proxy, 0.8 * variance)

    @pytest.mark.parametrize(
        "y_true, y_pred", [([0.0, 1.0], [1.0, 1.0]), ([1.0], [-1.0])]
    )
    def test_variances_must_be_positive(self, y_true, y_pred):
        with pytest.raises(ValueError, match="positive"):
            qlike(y_true, y_pred)


class TestMASE:
    def test_the_naive_forecast_of_the_training_data_scores_one(self):
        y = np.array([1.0, 3.0, 2.0, 5.0, 4.0])
        assert mase(y[1:], y[:-1], y) == pytest.approx(1)

    def test_scale_free(self):
        assert mase(10 * TEST, 10 * TRAIN[-4:-1], 10 * TRAIN, m=4) == pytest.approx(
            mase(TEST, TRAIN[-4:-1], TRAIN, m=4)
        )

    def test_dimensions_pool_their_naive_errors(self):
        train = np.array([[1.0, 10.0], [2.0, 13.0], [4.0, 12.0]])
        # naive errors 1, 2 and 3, 1: scale 7 / 4
        assert mase([[5.0, 12.0]], [[4.0, 12.0]], train) == pytest.approx(
            0.5 / (7 / 4)
        )

    def test_constant_training_data(self):
        assert mase([2.0], [1.0], [1.0, 1.0, 1.0]) == np.inf
        assert np.isnan(mase([1.0], [1.0], [1.0, 1.0, 1.0]))

    @pytest.mark.parametrize("m", [0, 12, 1.5, True])
    def test_m_must_fit_the_training_data(self, m):
        with pytest.raises(ValueError, match="m must be"):
            mase(TEST, TEST, TRAIN, m=m)
