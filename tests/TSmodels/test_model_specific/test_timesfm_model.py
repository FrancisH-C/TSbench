"""TimesFMModel, which forecasts with the pretrained model TimesFM 2.5.

Most tests use a fake model, which forecasts the last value of each context
with a normal law of standard deviation `SCALE`: they need the package timesfm,
but neither PyTorch nor the weights. The test of the real model needs PyTorch
and the weights in the cache of the Hugging Face Hub: it does not download
them, which take 925 MB.
"""

import importlib.util
import sys
from statistics import NormalDist

import numpy as np
import pytest
from numpy.random import PCG64, Generator

from TSbench.experiment import Experiment, ExperimentConfig, General, Output, Stage
from TSbench.metrics import crps_gaussian, mae
from TSbench.TSmodels import ARMA, GARCH, Constant, Oracle, TimesFMModel

SCALE = 2.0
MODEL = "google/timesfm-2.5-200m-pytorch"


class FakeModel:
    """Forecasts the last value of each context, with deviation SCALE.

    Like TimesFM, it forecasts after ``compile``, and returns the point
    forecasts and, for each, the mean and the quantiles at 10 %, ..., 90 %.

    """

    def __init__(self):
        self.config = None
        self.inputs = None

    def compile(self, forecast_config):
        self.config = forecast_config

    def forecast(self, horizon, inputs):
        assert self.config is not None and horizon <= self.config.max_horizon
        self.inputs = [np.asarray(x, dtype=float) for x in inputs]
        z = np.array([0.0] + [NormalDist().inv_cdf(q / 10) for q in range(1, 10)])
        last = np.array([x[-1] for x in self.inputs])
        point = np.repeat(last[:, None], horizon, axis=1)
        return point, point[..., None] + SCALE * z


needs_timesfm = pytest.mark.skipif(
    importlib.util.find_spec("timesfm") is None, reason="needs the package timesfm"
)


def _arma(N, seed=1):
    arma = ARMA(ar=[1, -0.6], ma=[1], rg=Generator(PCG64(seed)))
    arma.generate(N)
    return arma.get_data()


@needs_timesfm
def test_forecast_and_standard_deviation():
    """The forecast and the deviation come from the quantiles of TimesFM."""
    data = _arma(100)
    model = TimesFMModel(FakeModel(), std=True)
    assert str(model) == "TimesFM"
    assert model.feature_label.tolist() == ["returns", "vol"]
    model.set_data(data)
    assert model.train() is model
    forecast = model.forecast(3)
    assert forecast.index.get_level_values("timestamp").tolist() == [100, 101, 102]
    np.testing.assert_allclose(forecast["returns"], data["returns"].iloc[-1])
    np.testing.assert_allclose(forecast["vol"], SCALE)


@needs_timesfm
def test_each_dimension_and_its_context():
    """Each dimension is a context, all of it or `context_length` of it."""
    constant = Constant(dim=2, constant=np.array([0.3, 0.7]))
    constant.generate(40)
    fake = FakeModel()
    model = TimesFMModel(fake, dim=2)
    model.set_data(constant.get_data())
    values = model.forecast(2).to_numpy().reshape(2, 2)
    np.testing.assert_allclose(values, [[0.3, 0.7], [0.3, 0.7]])
    assert [x.shape for x in fake.inputs] == [(40,), (40,)]
    assert (fake.config.max_context, fake.config.max_horizon) == (40, 2)
    assert fake.config.per_core_batch_size == 2

    short = TimesFMModel(fake, dim=2, context_length=10)
    short.set_data(constant.get_data())
    short.forecast(2)
    assert [x.shape for x in fake.inputs] == [(10,), (10,)]
    assert fake.config.max_context == 10


@needs_timesfm
def test_context_limit():
    """The context and the horizon fit in the context limit of TimesFM."""
    fake = FakeModel()
    model = TimesFMModel(fake, context_length=20000)
    model.set_data(_arma(17000))
    model.forecast(130)
    # the horizon takes two patches of 128 observations
    assert fake.config.max_context == 16384 - 256


@needs_timesfm
def test_forecast_config():
    """The options of TimesFM replace those it recommends."""
    fake = FakeModel()
    model = TimesFMModel(fake, forecast_config={"use_continuous_quantile_head": False})
    model.set_data(_arma(50))
    model.forecast(1)
    assert fake.config.use_continuous_quantile_head is False
    assert fake.config.normalize_inputs and fake.config.fix_quantile_crossing
    assert not fake.config.return_backcast


@needs_timesfm
def test_errors():
    """Wrong models, context lengths and options are refused."""
    with pytest.raises(TypeError, match="model of TimesFM"):
        TimesFMModel(object())
    with pytest.raises(ValueError, match="context_length"):
        TimesFMModel(FakeModel(), context_length=0)
    with pytest.raises(ValueError, match="max_context"):
        TimesFMModel(FakeModel(), forecast_config={"max_context": 512})
    with pytest.raises(TypeError):
        TimesFMModel(FakeModel(), forecast_config={"no_such_option": True})


def test_without_timesfm(monkeypatch):
    """TSbench imports without timesfm, and TimesFMModel says how to install it."""
    monkeypatch.setitem(sys.modules, "timesfm", None)
    with pytest.raises(ImportError, match=r"TSbench\[timesfm\]"):
        TimesFMModel()


@needs_timesfm
def test_without_pytorch(monkeypatch):
    """Without PyTorch, loading TimesFM says how to install it."""
    import timesfm

    monkeypatch.delattr(timesfm, "TimesFM_2p5_200M_torch", raising=False)
    model = TimesFMModel()
    with pytest.raises(ImportError, match="PyTorch"):
        model.train()


@needs_timesfm
def test_experiment_with_timesfm(tmp_path):
    """TimesFM is scored against the oracle."""
    dgp = GARCH(A=[0.1], B=[0.8], C=0.2, drift=0.5, rg=Generator(PCG64(1)))
    timesfm = TimesFMModel(FakeModel(), std=True, name="TimesFM")
    oracle = Oracle(dgp, name="Oracle")
    window = {"end_index": 400}
    cfg = ExperimentConfig(
        general=General(data_path=str(tmp_path / "data")),
        generate=Stage(models=[dgp], params={"N": 450}),
        train=Stage(models=[timesfm], input_loaders_params=window),
        forecast=Stage(
            models=[timesfm, oracle], params={"T": 50}, input_loaders_params=window
        ),
        output=Output(metrics={"returns": [mae, crps_gaussian]}),
    )
    experiment = Experiment(cfg)
    experiment.run()

    df = experiment._output_df().xs("GARCH", level="ID").iloc[400:]
    scores = experiment.results["GARCH"]["TimesFM"]["returns"]
    assert scores["crps_gaussian"] == pytest.approx(
        crps_gaussian(df["returns"], df["returns_TimesFM"], df["vol_TimesFM"])
    )
    assert "TimesFM" in experiment.excess_summary().index.get_level_values("model")


def test_real_model():
    """TimesFM 2.5 forecasts an AR(1) and its deviation, and a constant."""
    timesfm = pytest.importorskip("timesfm")
    hub = pytest.importorskip("huggingface_hub")
    if not hasattr(timesfm, "TimesFM_2p5_200M_torch"):
        pytest.skip("TimesFM needs PyTorch")
    if not isinstance(hub.try_to_load_from_cache(MODEL, "model.safetensors"), str):
        pytest.skip(f"the weights of {MODEL} are not in the cache of the Hub")
    model = TimesFMModel(MODEL, std=True)
    model.set_data(_arma(400))
    forecast = model.train().forecast(3)
    assert np.isfinite(forecast.to_numpy()).all()
    # the innovations have deviation 1, the errors at 3 steps about 1.22
    np.testing.assert_allclose(forecast["vol"], [1.0, 1.17, 1.22], rtol=0.3)

    constant = Constant(dim=2, constant=np.array([0.3, 0.7]))
    constant.generate(50)
    # the same model, with the options of another TimesFMModel
    flat = TimesFMModel(model.pipeline, dim=2, context_length=32)
    flat.set_data(constant.get_data())
    # in float32, as TimesFM computes
    np.testing.assert_allclose(
        flat.forecast(1).to_numpy().ravel(), [0.3, 0.7], rtol=1e-5
    )
