"""StatsForecastModel, which trains and forecasts with statsforecast."""

import sys

import numpy as np
import pytest
from numpy.random import PCG64, Generator

from TSbench.experiment import Experiment, ExperimentConfig, General, Output, Stage
from TSbench.metrics import crps_gaussian, mae
from TSbench.TSmodels import GARCH, Constant, Oracle, StatsForecastModel

try:
    import statsforecast
except ImportError:
    statsforecast = None


@pytest.fixture(autouse=True)
def _needs_statsforecast(request):
    """Skip the tests that need statsforecast when it is missing."""
    if statsforecast is None and request.function is not test_without_statsforecast:
        pytest.skip("statsforecast is not installed")


def _garch(N, seed=1, drift=0.5):
    garch = GARCH(A=[0.1], B=[0.8], C=0.2, drift=drift, rg=Generator(PCG64(seed)))
    garch.generate(N)
    return garch.get_data()


def test_forecast_of_the_mean():
    """HistoricAverage forecasts the mean of the returns, after the data held."""
    from statsforecast.models import HistoricAverage

    data = _garch(300)
    model = StatsForecastModel(HistoricAverage())
    assert str(model) == "HistoricAverage"
    model.set_data(data)
    model.train()
    forecast = model.forecast(3)
    assert list(forecast.columns) == ["returns"]
    assert forecast.index.get_level_values("timestamp").tolist() == [300, 301, 302]
    np.testing.assert_allclose(forecast["returns"], data["returns"].mean())


def test_each_dimension_on_its_own():
    """Each dimension has its own copy of the model."""
    from statsforecast.models import Naive

    constant = Constant(dim=2, constant=np.array([0.3, 0.7]))
    constant.generate(40)
    model = StatsForecastModel(Naive(), dim=2)
    model.set_data(constant.get_data())
    model.train()
    values = model.forecast(2).to_numpy().reshape(2, 2)
    np.testing.assert_allclose(values, [[0.3, 0.7], [0.3, 0.7]])


def test_forward_keeps_the_parameters():
    """A model with `forward` applies its parameters to new data and series."""
    from statsforecast.models import ARIMA

    data = _garch(300)
    model = StatsForecastModel(ARIMA(order=(1, 0, 0), include_mean=True))
    model.set_data(data.iloc[:200])
    model.train()
    fitted = model.fitted[0]
    coef = dict(fitted.model_["coef"])
    phi, mean = coef["ar1"], coef["intercept"]
    for series in (data.iloc[:250], _garch(150, seed=2, drift=-1)):
        model.set_data(series)
        last = series["returns"].iloc[-1]
        forecast = model.forecast(1)["returns"].iloc[0]
        assert forecast == pytest.approx(mean + phi * (last - mean))
    assert model.fitted[0] is fitted
    assert dict(fitted.model_["coef"]) == coef


def test_model_without_forward_is_fitted_again_on_other_data():
    """A model without `forward` is fitted again on other data."""
    from statsforecast.models import HistoricAverage

    model = StatsForecastModel(HistoricAverage())
    model.set_data(_garch(200, seed=1))
    model.train()
    other = _garch(150, seed=2, drift=-1)
    model.set_data(other)
    assert model.forecast(1)["returns"].iloc[0] == pytest.approx(
        other["returns"].mean()
    )


def test_standard_deviation_of_normal_intervals():
    """With std=True, the deviation of normal intervals is recovered exactly."""
    from statsforecast.models import AutoETS

    model = StatsForecastModel(AutoETS(), std=True)
    assert model.feature_label.tolist() == ["returns", "vol"]
    model.set_data(_garch(300)[["returns"]])
    model.train()
    forecast = model.forecast(3)
    prediction = model.fitted[0].predict(h=3, level=[95])
    half_width = np.asarray(prediction["hi-95"]) - np.asarray(prediction["mean"])
    np.testing.assert_allclose(forecast["vol"], half_width / 1.959964, rtol=1e-5)


def test_conformal_intervals():
    """A model without intervals needs conformal ones for std=True."""
    from statsforecast.models import CrostonClassic
    from statsforecast.utils import ConformalIntervals

    data = _garch(300)
    model = StatsForecastModel(CrostonClassic(), std=True)
    model.set_data(data)
    model.train()
    with pytest.raises(ValueError, match="prediction_intervals"):
        model.forecast(1)

    intervals = ConformalIntervals(h=2, n_windows=5)
    model = StatsForecastModel(CrostonClassic(prediction_intervals=intervals), std=True)
    model.set_data(data)
    model.train()
    forecast = model.forecast(2)
    assert (forecast["vol"] > 0).all()


def test_errors():
    """Wrong models, GARCH and an untrained model are refused."""
    from statsforecast.models import ARCH, GARCH as SF_GARCH, Naive

    with pytest.raises(TypeError, match="forecasting model of statsforecast"):
        StatsForecastModel(object())
    for model in (SF_GARCH(1, 1), ARCH(1)):
        with pytest.raises(TypeError, match="ArchModel"):
            StatsForecastModel(model)
    with pytest.raises(ValueError, match="Train the model"):
        StatsForecastModel(Naive()).forecast(1)


def test_experiment_with_statsforecast_models(tmp_path):
    """Models of statsforecast are scored against the oracle."""
    from statsforecast.models import AutoARIMA, AutoETS

    dgp = GARCH(A=[0.1], B=[0.8], C=0.2, drift=0.5, rg=Generator(PCG64(1)))
    arima = StatsForecastModel(AutoARIMA(), name="AutoARIMA")
    ets = StatsForecastModel(AutoETS(), std=True, name="ETS")
    oracle = Oracle(dgp, name="Oracle")
    window = {"end_index": 400}
    cfg = ExperimentConfig(
        general=General(data_path=str(tmp_path / "data")),
        generate=Stage(models=[dgp], params={"N": 450}),
        train=Stage(models=[arima, ets], input_loaders_params=window),
        forecast=Stage(
            models=[arima, ets, oracle],
            params={"T": 50},
            input_loaders_params=window,
        ),
        output=Output(metrics={"returns": [mae, crps_gaussian]}),
    )
    experiment = Experiment(cfg)
    experiment.run()

    df = experiment._output_df().xs("GARCH", level="ID").iloc[400:]
    scores = experiment.results["GARCH"]
    assert scores["AutoARIMA"]["returns"]["mae"] == pytest.approx(
        mae(df["returns"], df["returns_AutoARIMA"])
    )
    assert scores["ETS"]["returns"]["crps_gaussian"] == pytest.approx(
        crps_gaussian(df["returns"], df["returns_ETS"], df["vol_ETS"])
    )
    excess = experiment.excess_summary()
    assert {"AutoARIMA", "ETS"} <= set(excess.index.get_level_values("model"))


def test_without_statsforecast(monkeypatch):
    """TSbench imports without statsforecast, and the adapter says how to install it."""
    monkeypatch.setitem(sys.modules, "statsforecast", None)
    monkeypatch.setitem(sys.modules, "statsforecast.models", None)
    with pytest.raises(ImportError, match=r"TSbench\[statsforecast\]"):
        StatsForecastModel(object())
