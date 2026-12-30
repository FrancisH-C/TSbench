"""rGARCH, which trains and forecasts with the R package rugarch.

The tests marked R need R with rugarch and jsonlite, and run with --run-R. They
run with every backend available: rpy2, and Rscript.
"""

import importlib.util

import numpy as np
import pytest
from numpy.random import PCG64, Generator

from TSbench.experiment import Experiment, ExperimentConfig, General, Output, Stage
from TSbench.metrics import crps_gaussian, mae, qlike_std
from TSbench.TSmodels import GARCH, rGARCH
from TSbench.TSmodels.R import backend as r_backend


def _has_rscript():
    try:
        r_backend.find_rscript()
    except RuntimeError:
        return False
    return True


BACKENDS = [
    pytest.param(
        "rpy2",
        marks=pytest.mark.skipif(
            importlib.util.find_spec("rpy2") is None, reason="rpy2 is not installed"
        ),
    ),
    pytest.param(
        "Rscript",
        marks=pytest.mark.skipif(not _has_rscript(), reason="Rscript is not found"),
    ),
]


def _garch_returns(N, seed=1):
    """Returns of GARCH(1,1) with mu = 0.5, omega = 0.2, alpha = 0.1, beta = 0.8."""
    garch = GARCH(
        A=np.array([0.1]),
        B=np.array([0.8]),
        C=0.2,
        drift=0.5,
        rg=Generator(PCG64(seed)),
    )
    garch.generate(N)
    return garch.get_data()


def _trained(backend, N=3000):
    model = rGARCH(backend=backend)
    model.set_data(_garch_returns(N))
    return model.train()


@pytest.mark.R
@pytest.mark.parametrize("backend", BACKENDS)
def test_train_recovers_the_parameters_of_garch(backend):
    coef = _trained(backend).coef

    assert set(coef) == {"mu", "omega", "alpha1", "beta1"}
    np.testing.assert_allclose(coef["mu"], 0.5, atol=0.1)
    np.testing.assert_allclose(coef["omega"], 0.2, atol=0.1)
    np.testing.assert_allclose(coef["alpha1"], 0.1, atol=0.05)
    np.testing.assert_allclose(coef["beta1"], 0.8, atol=0.1)


@pytest.mark.R
@pytest.mark.parametrize("backend", BACKENDS)
def test_forecast_follows_the_variance_recursion(backend):
    model = _trained(backend)
    returns = model.returns()
    model.forecast(5)
    forecast = np.asarray(model.get_data(tstype=np.ndarray)).reshape(5, 2)

    mu, omega = model.coef["mu"], model.coef["omega"]
    alpha, beta = model.coef["alpha1"], model.coef["beta1"]
    # filter the variance; its start, the mean squared error, fades out
    e = returns - mu
    h = np.mean(e**2)
    for t in range(len(e)):
        h = omega + alpha * (e[t - 1] ** 2 if t > 0 else h) + beta * h
    variance = [omega + alpha * e[-1] ** 2 + beta * h]
    for _ in range(4):
        variance.append(omega + (alpha + beta) * variance[-1])

    np.testing.assert_allclose(forecast[:, 0], mu)
    np.testing.assert_allclose(forecast[:, 1], np.sqrt(variance), rtol=1e-6)


@pytest.mark.R
def test_backends_agree():
    if importlib.util.find_spec("rpy2") is None or not _has_rscript():
        pytest.skip("needs rpy2 and Rscript")
    forecasts = []
    for backend in ("rpy2", "Rscript"):
        model = _trained(backend, N=500)
        model.forecast(3)
        forecasts.append(np.asarray(model.get_data(tstype=np.ndarray)))
    np.testing.assert_array_equal(forecasts[0], forecasts[1])


@pytest.mark.R
@pytest.mark.parametrize("backend", BACKENDS)
def test_forecast_with_given_coef_as_after_train(backend, tmp_path):
    model = _trained(backend, N=500)
    model.save_model(str(tmp_path / "rgarch.json"))
    loaded = rGARCH.load_model(str(tmp_path / "rgarch.json"))
    assert loaded.coef == model.coef

    for m in (model, loaded):
        m.set_data(_garch_returns(200, seed=2))
        m.forecast(3)
    np.testing.assert_array_equal(
        loaded.get_data(tstype=np.ndarray), model.get_data(tstype=np.ndarray)
    )


@pytest.mark.R
@pytest.mark.parametrize("backend", BACKENDS)
def test_warnings_of_r_become_python_warnings(backend):
    model = rGARCH(backend=backend)
    model.set_data(_garch_returns(50))
    with pytest.warns(UserWarning, match="less than 100 data"):
        model.train()


@pytest.mark.R
@pytest.mark.parametrize("backend", BACKENDS)
def test_errors_of_r_become_runtime_errors(backend):
    model = rGARCH(distribution="no such distribution", backend=backend)
    model.set_data(_garch_returns(200))
    with pytest.raises(RuntimeError, match="R failed"):
        model.train()


@pytest.mark.R
@pytest.mark.parametrize("backend", BACKENDS)
def test_experiment_benchmarks_rgarch(backend, tmp_path):
    rgarch = rGARCH(backend=backend)
    cfg = ExperimentConfig(
        general=General(data_path=str(tmp_path / "data")),
        generate=Stage(
            models=[GARCH(A=[0.1], B=[0.8], C=0.2, rg=Generator(PCG64(1)))],
            params={"N": 300},
        ),
        train=Stage(models=[rgarch], input_loaders_params={"end_index": 250}),
        forecast=Stage(
            models=[rgarch], params={"T": 50}, input_loaders_params={"end_index": 250}
        ),
        output=Output(metrics=[mae]),
    )
    experiment = Experiment(cfg)
    experiment.run()

    # the returns and their standard deviation, each with its metrics
    scores = experiment.results["GARCH"]["rGARCH"]
    assert set(scores) == {"returns", "vol"}
    assert all(set(per_metric) == {"mae"} for per_metric in scores.values())


@pytest.mark.R
@pytest.mark.parametrize("backend", BACKENDS)
def test_experiment_scores_the_forecast_distribution(backend, tmp_path):
    """rGARCH forecasts the deviation: the Gaussian scores and QLIKE use it."""
    rgarch = rGARCH(backend=backend)
    window = {"end_index": 250}
    cfg = ExperimentConfig(
        general=General(data_path=str(tmp_path / "data")),
        generate=Stage(
            models=[GARCH(A=[0.1], B=[0.8], C=0.2, rg=Generator(PCG64(1)))],
            params={"N": 300},
        ),
        train=Stage(models=[rgarch], input_loaders_params=window),
        forecast=Stage(models=[rgarch], params={"T": 50}, input_loaders_params=window),
        output=Output(metrics={"returns": [mae, crps_gaussian], "vol": [qlike_std]}),
    )
    experiment = Experiment(cfg)
    experiment.run()

    scores = experiment.results["GARCH"]["rGARCH"]
    df = experiment._output_df().xs("GARCH", level="ID").iloc[250:]
    assert scores["returns"]["crps_gaussian"] == pytest.approx(
        crps_gaussian(df["returns"], df["returns_rGARCH"], df["vol_rGARCH"])
    )
    # the true deviation of the GARCH series against its forecast
    assert scores["vol"]["qlike_std"] == pytest.approx(
        qlike_std(df["vol"], df["vol_rGARCH"])
    )


def test_import_and_create_without_r():
    model = rGARCH(q=2, p=1)
    assert (model.q, model.p) == (2, 1)
    assert list(model.feature_label) == ["returns", "vol"]


def test_rgarch_is_univariate():
    with pytest.raises(ValueError, match="dim"):
        rGARCH(dim=2)


def test_unknown_backend():
    with pytest.raises(ValueError, match="Rscript"):
        rGARCH(backend="Rserve")


def test_forecast_needs_parameters():
    model = rGARCH()
    model.set_data(np.zeros(10))
    with pytest.raises(ValueError, match="coef"):
        model.forecast(3)


def test_rscript_backend_without_r(monkeypatch):
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("R_HOME", raising=False)
    model = rGARCH(backend="Rscript")
    model.set_data(np.zeros(200))
    with pytest.raises(RuntimeError, match="R_HOME"):
        model.train()


def test_default_backend(monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(r_backend.importlib.util, "find_spec", lambda _: object())
        m.setattr(r_backend.os, "name", "posix")
        elsewhere = r_backend.default_backend()
        m.setattr(r_backend.os, "name", "nt")
        on_windows = r_backend.default_backend()
    assert elsewhere == "rpy2"
    assert on_windows == "Rscript"

    monkeypatch.setattr(r_backend.importlib.util, "find_spec", lambda _: None)
    assert r_backend.default_backend() == "Rscript"
