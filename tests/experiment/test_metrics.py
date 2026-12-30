"""Metrics of an experiment: per feature, with training values or deviations."""

from functools import partial

import numpy as np
import pytest
from numpy.random import PCG64, Generator

from TSbench.experiment import Experiment, ExperimentConfig, General, Output, Stage
from TSbench.metrics import (
    crps_gaussian,
    log_score_gaussian,
    mae,
    mase,
    pinball_loss,
    qlike_std,
)
from TSbench.TSmodels import GARCH, Constant
from TSbench.TSmodels.models import ForecastingModel

N = 120
TRAIN_END = 100


class GaussianConstant(ForecastingModel):
    """Forecasts the mean and the standard deviation of the training returns.

    With ``with_std=False``, the forecast of the deviation is missing.
    """

    def __init__(self, with_std=True, **model_args):
        self.with_std = with_std
        super().__init__(**model_args)

    def set_feature_label(self, feature_label=None):
        self.feature_label = np.array(feature_label or ["returns", "vol"])

    def train(self):
        returns = self.get_data(tstype=np.ndarray, features=self.feature_label[:1])
        returns = np.asarray(returns, dtype=float).ravel()
        returns = returns[~np.isnan(returns)]
        self.mean, self.std = returns.mean(), returns.std()
        return self

    def forecast(self, T, reset_timestamp=False, collision="overwrite"):
        std = self.std if self.with_std else np.nan
        return self.set_data(
            data=[np.full((T, 1), self.mean), np.full((T, 1), std)],
            reset_timestamp=reset_timestamp,
            collision=collision,
        )


def _experiment(path, metrics, std_features=None):
    """A GARCH series, forecast with and without a deviation."""
    forecasters = [
        GaussianConstant(name="Gaussian"),
        GaussianConstant(with_std=False, name="Point"),
    ]
    window = {"end_index": TRAIN_END}
    output = Output(metrics=metrics)
    if std_features is not None:
        output = Output(metrics=metrics, std_features=std_features)
    config = ExperimentConfig(
        general=General(data_path=str(path)),
        generate=Stage(
            models=[GARCH(A=[0.1], B=[0.8], C=0.2, rg=Generator(PCG64(1)))],
            params={"N": N},
        ),
        train=Stage(models=forecasters, input_loaders_params=window),
        forecast=Stage(
            models=forecasters, params={"T": N - TRAIN_END},
            input_loaders_params=window,
        ),
        output=output,
    )
    exp = Experiment(config)
    exp.run()
    return exp


def _values(exp, feature):
    """The actual values of a feature, and the forecasts of every model."""
    df = exp._output_df().xs("GARCH", level="ID")
    actual = df[feature].to_numpy(dtype=float)
    forecasts = {
        model: df[f"{feature}_{model}"].to_numpy(dtype=float)
        for model in ("Gaussian", "Point")
        if f"{feature}_{model}" in df
    }
    return actual, forecasts


def _metric_names(exp):
    """The names of the metrics of each model and feature of the series."""
    return {
        model: {feature: set(scores) for feature, scores in per_feature.items()}
        for model, per_feature in exp.results["GARCH"].items()
    }


def test_every_feature_has_its_metrics(tmp_path):
    exp = _experiment(tmp_path, [mae])
    assert set(exp.results["GARCH"]["Gaussian"]) == {"returns", "vol"}
    assert set(exp.results["GARCH"]["Point"]) == {"returns"}
    actual, forecasts = _values(exp, "vol")
    held_out = slice(TRAIN_END, N)
    assert exp.results["GARCH"]["Gaussian"]["vol"]["mae"] == pytest.approx(
        mae(actual[held_out], forecasts["Gaussian"][held_out])
    )
    frame = exp.results_frame()
    assert set(zip(frame["model"], frame["feature"], strict=True)) == {
        ("Gaussian", "returns"), ("Gaussian", "vol"), ("Point", "returns"),
    }


def test_metrics_per_feature(tmp_path):
    exp = _experiment(tmp_path, {"returns": [mae], "vol": [qlike_std]})
    assert _metric_names(exp) == {
        "Gaussian": {"returns": {"mae"}, "vol": {"qlike_std"}},
        "Point": {"returns": {"mae"}},
    }
    actual, forecasts = _values(exp, "vol")
    held_out = slice(TRAIN_END, N)
    assert exp.results["GARCH"]["Gaussian"]["vol"]["qlike_std"] == pytest.approx(
        qlike_std(actual[held_out], forecasts["Gaussian"][held_out])
    )


def test_a_feature_without_metrics_is_not_scored(tmp_path):
    exp = _experiment(tmp_path, {"vol": [mae]})
    assert _metric_names(exp) == {"Gaussian": {"vol": {"mae"}}}


def test_gaussian_scores_take_the_forecast_deviation(tmp_path):
    exp = _experiment(tmp_path, {"returns": [mae, crps_gaussian, log_score_gaussian]})
    returns, means = _values(exp, "returns")
    _, deviations = _values(exp, "vol")
    held_out = slice(TRAIN_END, N)
    scores = exp.results["GARCH"]["Gaussian"]["returns"]
    y, mean, std = (
        returns[held_out], means["Gaussian"][held_out], deviations["Gaussian"][held_out]
    )
    assert scores["crps_gaussian"] == pytest.approx(crps_gaussian(y, mean, std))
    assert scores["log_score_gaussian"] == pytest.approx(
        log_score_gaussian(y, mean, std)
    )
    # Point has no forecast of the deviation: only its point metric
    assert set(exp.results["GARCH"]["Point"]["returns"]) == {"mae"}


def test_without_std_features_the_gaussian_scores_are_left_out(tmp_path):
    exp = _experiment(tmp_path, {"returns": [mae, crps_gaussian]}, std_features={})
    assert set(exp.results["GARCH"]["Gaussian"]["returns"]) == {"mae"}


def test_mase_takes_the_training_values(tmp_path):
    exp = _experiment(tmp_path, {"returns": [mase, partial(mase, m=5)]})
    returns, forecasts = _values(exp, "returns")
    scores = exp.results["GARCH"]["Point"]["returns"]
    held_out = slice(TRAIN_END, N)
    y, y_pred, y_train = (
        returns[held_out], forecasts["Point"][held_out], returns[:TRAIN_END]
    )
    assert scores["mase"] == pytest.approx(mase(y, y_pred, y_train))
    assert scores["mase(m=5)"] == pytest.approx(mase(y, y_pred, y_train, m=5))


def test_compute_metrics_directly(tmp_path):
    exp = Experiment(ExperimentConfig(
        general=General(data_path=str(tmp_path)),
        output=Output(metrics={"returns": [mae, crps_gaussian, mase]}),
    ))
    y_true, y_pred = np.array([1.0, 2.0]), np.array([1.5, 1.5])
    assert exp.compute_metrics(y_true, y_pred, feature="returns") == {"mae": 0.5}
    assert exp.compute_metrics(y_true, y_pred, feature="vol") == {}
    scores = exp.compute_metrics(
        y_true, y_pred, feature="returns", std=np.ones(2),
        y_train=np.array([0.0, 1.0, 3.0]),
    )
    assert scores == {
        "mae": 0.5,
        "crps_gaussian": pytest.approx(crps_gaussian(y_true, y_pred, np.ones(2))),
        "mase": pytest.approx(0.5 / 1.5),
    }


class TestConfig:
    def test_a_metric_needs_arguments_the_experiment_gives(self):
        with pytest.raises(ValueError, match="quantile"):
            Output(metrics=[pinball_loss])
        Output(metrics=[partial(pinball_loss, quantile=0.9)])

    def test_metrics_per_feature_are_lists_of_callables(self):
        with pytest.raises(ValueError, match="feature names"):
            Output(metrics={1: [mae]})
        with pytest.raises(ValueError, match="list of callables"):
            Output(metrics={"returns": mae})

    def test_std_features(self):
        assert Output().std_features == {"returns": "vol"}
        with pytest.raises(ValueError, match="std_features"):
            Output(std_features={"returns": 1})

    def test_metric_names(self):
        from TSbench.experiment.config import metric_name

        assert metric_name(mae) == "mae"
        assert metric_name(partial(mase, m=12)) == "mase(m=12)"
        assert metric_name(partial(pinball_loss, quantile=0.1)) == (
            "pinball_loss(quantile=0.1)"
        )


def test_forecaster_of_fewer_features(tmp_path):
    """A forecaster of the returns only takes the GARCH series, with "vol"."""
    constant = Constant()
    window = {"end_index": TRAIN_END}
    config = ExperimentConfig(
        general=General(data_path=str(tmp_path)),
        generate=Stage(
            models=[GARCH(A=[0.1], B=[0.8], C=0.2, rg=Generator(PCG64(1)))],
            params={"N": N},
        ),
        train=Stage(models=[constant], input_loaders_params=window),
        forecast=Stage(
            models=[constant], params={"T": N - TRAIN_END}, input_loaders_params=window
        ),
        output=Output(metrics=[mae]),
    )
    exp = Experiment(config)
    exp.run()

    df = exp._output_df().xs("GARCH", level="ID")
    actual = df["returns"].to_numpy(dtype=float)
    forecast = df["returns_Constant"].to_numpy(dtype=float)[TRAIN_END:]
    assert set(exp.results["GARCH"]["Constant"]) == {"returns"}
    assert exp.results["GARCH"]["Constant"]["returns"]["mae"] == pytest.approx(
        mae(actual[TRAIN_END:], forecast)
    )
    # the constant is the mean of the training returns
    np.testing.assert_allclose(forecast, actual[:TRAIN_END].mean())
