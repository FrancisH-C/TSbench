"""DartsModel, which trains and forecasts with the models of Darts."""

import sys

import numpy as np
import pytest
from numpy.random import PCG64, Generator

from TSbench.experiment import Experiment, ExperimentConfig, General, Output, Stage
from TSbench.metrics import crps_gaussian, mae
from TSbench.TSmodels import GARCH, Constant, DartsModel, Oracle

try:
    import darts
except ImportError:
    darts = None


@pytest.fixture(autouse=True)
def _needs_darts(request):
    """Skip the tests that need Darts when it is missing."""
    if darts is None and request.function is not test_without_darts:
        pytest.skip("Darts is not installed")


def _garch(N, seed=1, drift=0.5):
    garch = GARCH(A=[0.1], B=[0.8], C=0.2, drift=drift, rg=Generator(PCG64(seed)))
    garch.generate(N)
    return garch.get_data()


def test_forecast_of_the_mean():
    """NaiveMean forecasts the mean of the returns, after the data held."""
    from darts.models import NaiveMean

    data = _garch(300)
    model = DartsModel(NaiveMean())
    assert str(model) == "NaiveMean"
    model.set_data(data)
    model.train()
    forecast = model.forecast(3)
    assert list(forecast.columns) == ["returns"]
    assert forecast.index.get_level_values("timestamp").tolist() == [300, 301, 302]
    np.testing.assert_allclose(forecast["returns"], data["returns"].mean())


def test_each_dimension_on_its_own():
    """Each dimension has its own copy of the model."""
    from darts.models import NaiveSeasonal

    constant = Constant(dim=2, constant=np.array([0.3, 0.7]))
    constant.generate(40)
    model = DartsModel(NaiveSeasonal(K=1), dim=2)
    model.set_data(constant.get_data())
    model.train()
    values = model.forecast(2).to_numpy().reshape(2, 2)
    np.testing.assert_allclose(values, [[0.3, 0.7], [0.3, 0.7]])


def test_transferable_model_keeps_its_parameters():
    """A regression model forecasts new data, and other series, unrefitted."""
    from darts.models import LinearRegressionModel

    data = _garch(300)
    model = DartsModel(LinearRegressionModel(lags=1))
    model.set_data(data.iloc[:200])
    model.train()
    regression = model.fitted[0].model
    intercept, slope = regression.intercept_, regression.coef_[0]
    model.set_data(data.iloc[:250])
    forecast = model.forecast(1)["returns"].iloc[0]
    assert forecast == pytest.approx(intercept + slope * data["returns"].iloc[249])
    other = _garch(150, seed=2, drift=-1)
    model.set_data(other)
    forecast = model.forecast(1)["returns"].iloc[0]
    assert forecast == pytest.approx(intercept + slope * other["returns"].iloc[-1])
    assert model.fitted[0].model is regression


def test_local_model_is_fitted_again_on_other_data():
    """A model that forecasts only its training series is fitted again."""
    from darts.models import NaiveMean

    model = DartsModel(NaiveMean())
    model.set_data(_garch(200, seed=1))
    model.train()
    other = _garch(150, seed=2, drift=-1)
    model.set_data(other)
    assert model.forecast(1)["returns"].iloc[0] == pytest.approx(
        other["returns"].mean()
    )


def test_standard_deviation():
    """With std=True, the second feature is the deviation of the paths."""
    from darts.models import ExponentialSmoothing

    model = DartsModel(
        ExponentialSmoothing(trend=None, seasonal=None), std=True, num_samples=2000
    )
    assert model.feature_label.tolist() == ["returns", "vol"]
    model.set_data(_garch(300)[["returns"]])
    model.train()
    forecast = model.forecast(3)
    point = model.fitted[0].predict(3).values().ravel()
    np.testing.assert_allclose(forecast["returns"], point)
    residual_std = _garch(300)["returns"].std()
    np.testing.assert_allclose(forecast["vol"], residual_std, rtol=0.1)


def test_errors():
    """Wrong models and an untrained model are refused."""
    from darts.models import NaiveMean

    with pytest.raises(TypeError, match="forecasting model of Darts"):
        DartsModel(object())
    with pytest.raises(ValueError, match="not probabilistic"):
        DartsModel(NaiveMean(), std=True)
    with pytest.raises(ValueError, match="Train the model"):
        DartsModel(NaiveMean()).forecast(1)


def test_experiment_with_darts_models(tmp_path):
    """Models of Darts are scored against the oracle."""
    from darts.models import ExponentialSmoothing, LinearRegressionModel

    dgp = GARCH(A=[0.1], B=[0.8], C=0.2, drift=0.5, rg=Generator(PCG64(1)))
    regression = DartsModel(LinearRegressionModel(lags=2), name="LR")
    smoothing = DartsModel(
        ExponentialSmoothing(trend=None, seasonal=None), std=True, name="ES"
    )
    oracle = Oracle(dgp, name="Oracle")
    window = {"end_index": 400}
    cfg = ExperimentConfig(
        general=General(data_path=str(tmp_path / "data")),
        generate=Stage(models=[dgp], params={"N": 450}),
        train=Stage(models=[regression, smoothing], input_loaders_params=window),
        forecast=Stage(
            models=[regression, smoothing, oracle],
            params={"T": 50},
            input_loaders_params=window,
        ),
        output=Output(metrics={"returns": [mae, crps_gaussian]}),
    )
    experiment = Experiment(cfg)
    experiment.run()

    df = experiment._output_df().xs("GARCH", level="ID").iloc[400:]
    scores = experiment.results["GARCH"]
    assert scores["LR"]["returns"]["mae"] == pytest.approx(
        mae(df["returns"], df["returns_LR"])
    )
    assert scores["ES"]["returns"]["crps_gaussian"] == pytest.approx(
        crps_gaussian(df["returns"], df["returns_ES"], df["vol_ES"])
    )
    excess = experiment.excess_summary()
    assert {"LR", "ES"} <= set(excess.index.get_level_values("model"))


def test_without_darts(monkeypatch):
    """TSbench imports without Darts, and DartsModel says how to install it."""
    monkeypatch.setitem(sys.modules, "darts", None)
    with pytest.raises(ImportError, match=r"TSbench\[darts\]"):
        DartsModel(object())
