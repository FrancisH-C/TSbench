"""SktimeModel, which trains and forecasts with the forecasters of sktime."""

import sys

import numpy as np
import pytest
from numpy.random import PCG64, Generator

from TSbench.experiment import Experiment, ExperimentConfig, General, Output, Stage
from TSbench.metrics import crps_gaussian, mae
from TSbench.TSmodels import GARCH, Constant, Oracle, SktimeModel

try:
    import sktime
except ImportError:
    sktime = None


@pytest.fixture(autouse=True)
def _needs_sktime(request):
    """Skip the tests that need sktime when it is missing."""
    if sktime is None and request.function is not test_without_sktime:
        pytest.skip("sktime is not installed")


def _naive(strategy="last"):
    from sktime.forecasting.naive import NaiveForecaster

    return NaiveForecaster(strategy=strategy)


def _garch(N, seed=1, drift=0.5):
    garch = GARCH(A=[0.1], B=[0.8], C=0.2, drift=drift, rg=Generator(PCG64(seed)))
    garch.generate(N)
    return garch.get_data()


def test_forecast_of_the_mean():
    """The naive mean forecaster forecasts the mean of the returns."""
    data = _garch(300)
    model = SktimeModel(_naive("mean"))
    model.set_data(data)
    model.train()
    forecast = model.forecast(3)
    assert list(forecast.columns) == ["returns"]
    assert forecast.index.get_level_values("timestamp").tolist() == [300, 301, 302]
    np.testing.assert_allclose(forecast["returns"], data["returns"].mean())


def test_default_name_and_unfitted_forecaster():
    """The model is named after the forecaster, which stays unfitted."""
    forecaster = _naive()
    model = SktimeModel(forecaster)
    assert str(model) == "NaiveForecaster"
    model.set_data(_garch(50))
    model.train()
    assert not forecaster.is_fitted


def test_each_dimension_on_its_own():
    """Each dimension has its own copy of the forecaster."""
    constant = Constant(dim=2, constant=np.array([0.3, 0.7]))
    constant.generate(40)
    model = SktimeModel(_naive(), dim=2)
    model.set_data(constant.get_data())
    model.train()
    values = model.forecast(2).to_numpy().reshape(2, 2)
    np.testing.assert_allclose(values, [[0.3, 0.7], [0.3, 0.7]])


def test_forecast_after_new_data_keeps_the_parameters():
    """New observations move the forecast forward, without refitting."""
    from sktime.forecasting.arima import StatsModelsARIMA

    data = _garch(300)
    model = SktimeModel(StatsModelsARIMA(order=(1, 0, 0)))
    model.set_data(data.iloc[:200])
    model.train()
    params = model.fitted[0].get_fitted_params()
    model.set_data(data.iloc[:250])
    model.forecast(1)
    assert model.fitted[0].get_fitted_params() == params

    last = SktimeModel(_naive())
    last.set_data(data.iloc[:200])
    last.train()
    last.set_data(data.iloc[:250])
    assert last.forecast(1)["returns"].iloc[0] == data["returns"].iloc[249]


def test_another_series_is_fitted_again():
    """Data that does not continue the training data gets its own fit."""
    model = SktimeModel(_naive())
    model.set_data(_garch(200, seed=1))
    model.train()
    other = _garch(150, seed=2, drift=-1)
    model.set_data(other)
    assert model.forecast(1)["returns"].iloc[0] == other["returns"].iloc[-1]


def test_standard_deviation():
    """With std=True, the second feature is the forecast deviation."""
    from sktime.forecasting.arima import StatsModelsARIMA

    model = SktimeModel(StatsModelsARIMA(order=(1, 0, 0)), std=True)
    assert model.feature_label.tolist() == ["returns", "vol"]
    model.set_data(_garch(300)[["returns"]])
    model.train()
    forecast = model.forecast(4)
    variance = model.fitted[0].predict_var(fh=[1, 2, 3, 4])
    np.testing.assert_allclose(forecast["vol"], np.sqrt(variance.to_numpy().ravel()))
    assert (np.diff(forecast["vol"]) >= 0).all()


def test_errors():
    """Wrong forecasters and an untrained model are refused."""
    with pytest.raises(TypeError, match="forecaster of sktime"):
        SktimeModel(object())
    forecaster = _naive()
    forecaster.set_tags(**{"capability:pred_int": False})
    with pytest.raises(ValueError, match="prediction intervals"):
        SktimeModel(forecaster, std=True)
    with pytest.raises(ValueError, match="Train the model"):
        SktimeModel(_naive()).forecast(1)


def test_experiment_with_sktime_forecasters(tmp_path):
    """Forecasters of sktime are scored against the oracle."""
    from sktime.forecasting.arima import StatsModelsARIMA

    dgp = GARCH(A=[0.1], B=[0.8], C=0.2, drift=0.5, rg=Generator(PCG64(1)))
    naive = SktimeModel(_naive("mean"), name="Mean")
    arima = SktimeModel(StatsModelsARIMA(order=(1, 0, 0)), std=True, name="AR1")
    oracle = Oracle(dgp, name="Oracle")
    window = {"end_index": 400}
    cfg = ExperimentConfig(
        general=General(data_path=str(tmp_path / "data")),
        generate=Stage(models=[dgp], params={"N": 450}),
        train=Stage(models=[naive, arima], input_loaders_params=window),
        forecast=Stage(
            models=[naive, arima, oracle],
            params={"T": 50},
            input_loaders_params=window,
        ),
        output=Output(metrics={"returns": [mae, crps_gaussian]}),
    )
    experiment = Experiment(cfg)
    experiment.run()

    df = experiment._output_df().xs("GARCH", level="ID").iloc[400:]
    scores = experiment.results["GARCH"]
    assert scores["Mean"]["returns"]["mae"] == pytest.approx(
        mae(df["returns"], df["returns_Mean"])
    )
    assert scores["AR1"]["returns"]["crps_gaussian"] == pytest.approx(
        crps_gaussian(df["returns"], df["returns_AR1"], df["vol_AR1"])
    )
    excess = experiment.excess_summary()
    assert {"Mean", "AR1"} <= set(excess.index.get_level_values("model"))


def test_without_sktime(monkeypatch):
    """TSbench imports without sktime, and SktimeModel says how to install it."""
    monkeypatch.setitem(sys.modules, "sktime", None)
    monkeypatch.setitem(sys.modules, "sktime.forecasting.base", None)
    with pytest.raises(ImportError, match=r"TSbench\[sktime\]"):
        SktimeModel(object())
