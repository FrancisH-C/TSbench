"""ChronosModel, which forecasts with the pretrained models of Chronos.

Most tests use a fake pipeline, which forecasts the last value of each context
with a normal law of standard deviation `SCALE`: they run without PyTorch and
without downloading a model. The tests of the real models need
chronos-forecasting and the Hugging Face Hub, or its cache.
"""

import sys
from statistics import NormalDist

import numpy as np
import pytest
from numpy.random import PCG64, Generator

from TSbench.experiment import Experiment, ExperimentConfig, General, Output, Stage
from TSbench.metrics import crps_gaussian, mae
from TSbench.TSmodels import ARMA, GARCH, ChronosModel, Constant, Oracle

SCALE = 2.0


class FakePipeline:
    """Forecasts the last value of each context, with deviation SCALE.

    It returns its forecasts as Chronos-Bolt does, in arrays over the series,
    or, with ``lists=True``, as Chronos-3 does, in one array per series.

    """

    def __init__(self, lists=False):
        self.lists = lists
        self.inputs = None

    def predict_quantiles(self, inputs, prediction_length, quantile_levels):
        self.inputs = [np.asarray(x, dtype=float) for x in inputs]
        z = np.array([NormalDist().inv_cdf(q) for q in quantile_levels])
        quantiles, means = [], []
        for context in self.inputs:
            context = context.reshape(-1, context.shape[-1])
            last = context[:, -1]
            mean = np.repeat(last[:, None], prediction_length, axis=1)
            means.append(mean)
            quantiles.append(mean[..., None] + SCALE * z)
        if self.lists:
            return quantiles, means
        return np.concatenate(quantiles), np.concatenate(means)


def _arma(N, seed=1):
    arma = ARMA(ar=[1, -0.6], ma=[1], rg=Generator(PCG64(seed)))
    arma.generate(N)
    return arma.get_data()


@pytest.mark.parametrize("lists", [False, True])
def test_forecast_and_standard_deviation(lists):
    """The forecast and the deviation come from the quantiles of Chronos."""
    data = _arma(100)
    model = ChronosModel(FakePipeline(lists), std=True)
    assert str(model) == "Chronos"
    assert model.feature_label.tolist() == ["returns", "vol"]
    model.set_data(data)
    assert model.train() is model
    forecast = model.forecast(3)
    assert forecast.index.get_level_values("timestamp").tolist() == [100, 101, 102]
    np.testing.assert_allclose(forecast["returns"], data["returns"].iloc[-1])
    np.testing.assert_allclose(forecast["vol"], SCALE)


def test_each_dimension_and_context_length():
    """Each dimension is a context, of at most `context_length` observations."""
    pipeline = FakePipeline()
    constant = Constant(dim=2, constant=np.array([0.3, 0.7]))
    constant.generate(40)
    model = ChronosModel(pipeline, dim=2, context_length=10)
    model.set_data(constant.get_data())
    values = model.forecast(2).to_numpy().reshape(2, 2)
    np.testing.assert_allclose(values, [[0.3, 0.7], [0.3, 0.7]])
    assert [x.shape for x in pipeline.inputs] == [(10,), (10,)]


def test_joint_forecast():
    """With joint=True, the dimensions are one multivariate context."""
    pipeline = FakePipeline(lists=True)
    constant = Constant(dim=2, constant=np.array([0.3, 0.7]))
    constant.generate(40)
    model = ChronosModel(pipeline, dim=2, joint=True, std=True)
    model.set_data(constant.get_data())
    forecast = model.forecast(2)
    assert [x.shape for x in pipeline.inputs] == [(2, 40)]
    np.testing.assert_allclose(
        forecast["returns"].to_numpy().reshape(2, 2), [[0.3, 0.7], [0.3, 0.7]]
    )
    np.testing.assert_allclose(forecast["vol"], SCALE)


def test_errors():
    """Wrong models and context lengths are refused."""
    with pytest.raises(TypeError, match="model of Chronos"):
        ChronosModel(object())
    with pytest.raises(ValueError, match="context_length"):
        ChronosModel(FakePipeline(), context_length=0)


def test_without_chronos(monkeypatch):
    """TSbench imports without chronos, and ChronosModel says how to install it."""
    monkeypatch.setitem(sys.modules, "chronos", None)
    with pytest.raises(ImportError, match=r"TSbench\[chronos\]"):
        ChronosModel("amazon/chronos-bolt-tiny")
    # a pipeline already loaded needs no import
    ChronosModel(FakePipeline()).set_data(_arma(10))


def test_experiment_with_chronos(tmp_path):
    """A model of Chronos is scored against the oracle."""
    dgp = GARCH(A=[0.1], B=[0.8], C=0.2, drift=0.5, rg=Generator(PCG64(1)))
    chronos = ChronosModel(FakePipeline(), std=True, name="Chronos")
    oracle = Oracle(dgp, name="Oracle")
    window = {"end_index": 400}
    cfg = ExperimentConfig(
        general=General(data_path=str(tmp_path / "data")),
        generate=Stage(models=[dgp], params={"N": 450}),
        train=Stage(models=[chronos], input_loaders_params=window),
        forecast=Stage(
            models=[chronos, oracle], params={"T": 50}, input_loaders_params=window
        ),
        output=Output(metrics={"returns": [mae, crps_gaussian]}),
    )
    experiment = Experiment(cfg)
    experiment.run()

    df = experiment._output_df().xs("GARCH", level="ID").iloc[400:]
    scores = experiment.results["GARCH"]["Chronos"]["returns"]
    assert scores["crps_gaussian"] == pytest.approx(
        crps_gaussian(df["returns"], df["returns_Chronos"], df["vol_Chronos"])
    )
    assert "Chronos" in experiment.excess_summary().index.get_level_values("model")


def _pipeline(name):
    """Load a model of Chronos, or skip when it is not available."""
    chronos = pytest.importorskip("chronos")
    try:
        return chronos.BaseChronosPipeline.from_pretrained(name, device_map="cpu")
    except OSError as error:
        pytest.skip(f"{name} cannot be loaded: {error}")


def test_real_models():
    """Chronos-Bolt and Chronos-3 forecast an AR(1) and its deviation."""
    data = _arma(400)
    bolt = _pipeline("amazon/chronos-bolt-tiny")
    chronos3 = _pipeline("amazon/chronos-3-tiny")
    for pipeline in (bolt, chronos3):
        model = ChronosModel(pipeline, std=True)
        model.set_data(data)
        forecast = model.forecast(3)
        assert np.isfinite(forecast.to_numpy()).all()
        # the innovations have deviation 1, the errors at 3 steps about 1.22
        np.testing.assert_allclose(forecast["vol"], [1.0, 1.17, 1.22], rtol=0.3)

    constant = Constant(dim=2, constant=np.array([0.3, 0.7]))
    constant.generate(50)
    joint = ChronosModel(chronos3, dim=2, joint=True)
    joint.set_data(constant.get_data())
    # in float32, as Chronos computes
    np.testing.assert_allclose(
        joint.forecast(1).to_numpy().ravel(), [0.3, 0.7], rtol=1e-5
    )
    univariate = ChronosModel(bolt, dim=2, joint=True)
    univariate.set_data(constant.get_data())
    with pytest.raises(ValueError, match="univariate"):
        univariate.forecast(1)
