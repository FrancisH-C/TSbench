"""ArchModel, which trains, forecasts and generates with the package arch."""

import sys

import numpy as np
import pytest
from numpy.random import PCG64, Generator

from TSbench.experiment import Experiment, ExperimentConfig, General, Output, Stage
from TSbench.metrics import crps_gaussian, mae, qlike_std
from TSbench.TSmodels import GARCH, ArchModel, rGARCH

try:
    import arch
except ImportError:
    arch = None


@pytest.fixture(autouse=True)
def _needs_arch(request):
    """Skip the tests that need arch when it is missing."""
    if arch is None and request.function is not test_without_arch:
        pytest.skip("arch is not installed")


# mu = 0.5, omega = 0.2, alpha = 0.1, beta = 0.8, as GARCH(A, B, C, drift)
TRUE_COEF = {"mu": 0.5, "omega": 0.2, "alpha[1]": 0.1, "beta[1]": 0.8}

SPECIFICATIONS = [
    {},
    {"o": 1, "dist": "t"},
    {"vol": "egarch", "o": 1},
    {"mean": "ar", "lags": 1, "dist": "skewt"},
    {"mean": "zero", "power": 1.0, "dist": "ged"},
]


def _garch_returns(N, seed=1):
    """Returns of the GARCH(1,1) of TRUE_COEF."""
    garch = GARCH(A=[0.1], B=[0.8], C=0.2, drift=0.5, rg=Generator(PCG64(seed)))
    garch.generate(N)
    return garch.get_data()


def _reference(returns, **specification):
    """The model of arch on the returns."""
    return arch.arch_model(returns, **specification)


def _generator(state):
    """A generator in the given state, to draw what the model draws."""
    generator = Generator(PCG64())
    generator.bit_generator.state = state
    return generator


def _trained(N=2000, **specification):
    model = ArchModel(**specification)
    model.set_data(_garch_returns(N))
    return model.train()


@pytest.mark.parametrize("specification", SPECIFICATIONS)
def test_train_gives_the_estimates_of_arch(specification):
    model = _trained(**specification)
    expected = _reference(model.returns(), **specification).fit(disp="off").params
    assert list(model.coef) == list(expected.index) == model.parameter_names()
    np.testing.assert_allclose(list(model.coef.values()), expected.to_numpy())


@pytest.mark.parametrize("specification", [SPECIFICATIONS[i] for i in (0, 1, 3)])
def test_forecast_gives_the_analytic_forecasts_of_arch(specification):
    model = _trained(**specification)
    returns = model.returns()
    forecast = model.forecast(5)

    result = _reference(returns, **specification).fit(disp="off")
    expected = result.forecast(horizon=5, reindex=False)
    np.testing.assert_allclose(forecast["returns"], expected.mean.to_numpy()[-1])
    np.testing.assert_allclose(
        forecast["vol"], np.sqrt(expected.variance.to_numpy()[-1])
    )
    # after the returns the model held
    assert list(forecast.index.get_level_values("timestamp")) == list(
        range(2000, 2005)
    )


def test_forecast_with_given_coef_after_new_returns():
    model = ArchModel(coef=TRUE_COEF)
    returns = _garch_returns(300, seed=5)
    model.set_data(returns)
    forecast = model.forecast(3)

    values = returns["returns"].to_numpy()
    expected = _reference(values).forecast(
        np.array(list(TRUE_COEF.values())), horizon=3, reindex=False
    )
    np.testing.assert_allclose(forecast["vol"], np.sqrt(expected.variance.iloc[-1]))
    np.testing.assert_allclose(forecast["returns"], 0.5)


@pytest.mark.parametrize("method", ["simulation", "bootstrap"])
def test_forecasts_by_simulation_follow_the_random_generator(method):
    def forecast(seed):
        model = ArchModel(
            vol="egarch",
            o=1,
            method=method,
            simulations=200,
            rg=Generator(PCG64(seed)),
        )
        model.set_data(_garch_returns(500))
        model.coef = model.train().coef
        return model.forecast(4)

    first, again, other = forecast(1), forecast(1), forecast(2)
    np.testing.assert_array_equal(first.to_numpy(), again.to_numpy())
    assert not np.allclose(first["vol"], other["vol"])
    # one step ahead, the variance is known
    assert first["vol"].iloc[0] == pytest.approx(other["vol"].iloc[0])


def test_forecast_by_simulation_is_that_of_arch():
    model = ArchModel(method="simulation", simulations=300, coef=TRUE_COEF)
    model.set_data(_garch_returns(500))
    returns = model.returns()
    state = model.rg.bit_generator.state
    forecast = model.forecast(4)

    reference = _reference(returns)
    reference.distribution = arch.univariate.Normal(seed=_generator(state))
    expected = reference.forecast(
        np.array(list(TRUE_COEF.values())),
        horizon=4,
        method="simulation",
        simulations=300,
        reindex=False,
    )
    np.testing.assert_allclose(forecast["vol"], np.sqrt(expected.variance.iloc[-1]))


def test_generate_gives_the_simulation_of_arch():
    model = ArchModel(dist="t", coef={**TRUE_COEF, "nu": 6}, rg=Generator(PCG64(4)))
    state = model.rg.bit_generator.state
    data = model.generate(50)

    reference = _reference(None, dist="t")
    reference.distribution = arch.univariate.StudentsT(seed=_generator(state))
    expected = reference.simulate([0.5, 0.2, 0.1, 0.8, 6], 50, burn=500)
    np.testing.assert_allclose(data["returns"], expected["data"])
    np.testing.assert_allclose(data["vol"], expected["volatility"])
    assert list(data.index.get_level_values("timestamp")) == list(range(50))


def test_forecast_of_power_1_by_simulation():
    """Analytic forecasts of more than one step need a power of 2."""
    model = ArchModel(power=1.0, coef=TRUE_COEF)
    model.set_data(_garch_returns(500))
    with pytest.raises(ValueError, match="[Aa]nalytic"):
        model.forecast(3)
    model.method = "simulation"
    model.set_data(_garch_returns(500))
    assert np.all(np.isfinite(model.forecast(3)["vol"]))


def test_generate_then_train_recovers_the_parameters():
    coef = {"mu": 0.0, "omega": 0.1, "alpha[1]": 0.1, "gamma[1]": 0.1, "beta[1]": 0.8}
    model = ArchModel(o=1, coef=coef, rg=Generator(PCG64(6)))
    model.generate(5000)
    estimate = model.train().coef
    for name, value in coef.items():
        assert estimate[name] == pytest.approx(value, abs=0.06), name


def test_estimates_the_garch_process_of_tsbench():
    """arch recovers the parameters of a series that GARCH generates."""
    model = ArchModel()
    model.set_data(_garch_returns(8000, seed=2))
    estimate = model.train().coef
    for name, value in TRUE_COEF.items():
        assert estimate[name] == pytest.approx(value, abs=0.05), name


def test_generate_is_a_process_of_garch():
    """With the coefficients of GARCH, the series has its variance."""
    model = ArchModel(coef=TRUE_COEF, rg=Generator(PCG64(7)))
    returns = model.generate(100000)["returns"].to_numpy()
    garch = _garch_returns(100000, seed=7)["returns"].to_numpy()
    # omega / (1 - alpha - beta)
    assert returns.var() == pytest.approx(2.0, rel=0.05)
    assert garch.var() == pytest.approx(2.0, rel=0.05)
    assert returns.mean() == pytest.approx(0.5, abs=0.02)


def test_parameter_names():
    assert ArchModel().parameter_names() == list(TRUE_COEF)
    assert ArchModel(mean="ar", lags=2, o=1, dist="skewt").parameter_names() == [
        "Const",
        "y[1]",
        "y[2]",
        "omega",
        "alpha[1]",
        "gamma[1]",
        "beta[1]",
        "eta",
        "lambda",
    ]


def test_coef_are_in_the_order_of_arch():
    coef = dict(reversed(list(TRUE_COEF.items())))
    model = ArchModel(coef={name: np.float64(value) for name, value in coef.items()})
    assert list(model.coef) == list(TRUE_COEF)
    assert all(type(value) is float for value in model.coef.values())


def test_refuses_coef_of_another_model():
    with pytest.raises(ValueError, match=r"missing \['nu'\], unknown \['eta'\]"):
        ArchModel(dist="t", coef={**TRUE_COEF, "eta": 5})


def test_needs_parameters_to_forecast_or_generate():
    model = ArchModel()
    model.set_data(_garch_returns(100))
    with pytest.raises(ValueError, match="Train the model"):
        model.forecast(2)
    with pytest.raises(ValueError, match="Train the model"):
        model.generate(2)


def test_refuses_invalid_arguments():
    with pytest.raises(ValueError, match="univariate"):
        ArchModel(dim=2)
    with pytest.raises(ValueError, match="method"):
        ArchModel(method="exact")
    with pytest.raises(ValueError, match="2 entries"):
        ArchModel(feature_label=["returns"])
    # arch checks the specification
    with pytest.raises(ValueError):
        ArchModel(vol="unknown")


def test_train_raises_when_arch_does_not_converge():
    model = ArchModel(fit_options={"options": {"maxiter": 1}, "show_warning": False})
    model.set_data(_garch_returns(500))
    with pytest.raises(RuntimeError, match="arch could not estimate"):
        model.train()


def test_fit_options_go_to_arch():
    model = ArchModel(fit_options={"starting_values": np.array([0.5, 0.2, 0.1, 0.8])})
    model.set_data(_garch_returns(1000))
    assert model.train().coef["beta[1]"] == pytest.approx(
        _reference(model.returns()).fit(disp="off").params["beta[1]"], abs=1e-4
    )


def test_feature_label():
    model = ArchModel(feature_label=["r", "sigma"], coef=TRUE_COEF)
    assert list(model.generate(10).columns) == ["r", "sigma"]
    model.train()
    assert list(model.forecast(2).columns) == ["r", "sigma"]


def test_json_round_trip(tmp_path):
    model = ArchModel(mean="har", lags=[1, 5], o=1, method="simulation")
    model.set_data(_garch_returns(500))
    model.train()
    model.save_model(str(tmp_path / "model.json"))
    loaded = ArchModel.load_model(str(tmp_path / "model.json"))
    assert loaded.coef == model.coef
    assert list(loaded.lags) == [1, 5]
    assert (loaded.mean, loaded.o, loaded.method) == ("har", 1, "simulation")


def test_experiment_with_arch_forecasters(tmp_path):
    """Two forecasters of arch, scored on their mean and their deviation."""
    gjr = ArchModel(o=1, name="GJR")
    garch = ArchModel(name="GARCH-arch")
    window = {"end_index": 400}
    cfg = ExperimentConfig(
        general=General(data_path=str(tmp_path / "data")),
        generate=Stage(
            models=[GARCH(A=[0.1], B=[0.8], C=0.2, rg=Generator(PCG64(1)))],
            params={"N": 450},
        ),
        train=Stage(models=[garch, gjr], input_loaders_params=window),
        forecast=Stage(
            models=[garch, gjr], params={"T": 50}, input_loaders_params=window
        ),
        output=Output(metrics={"returns": [mae, crps_gaussian], "vol": [qlike_std]}),
    )
    experiment = Experiment(cfg)
    experiment.run()

    df = experiment._output_df().xs("GARCH", level="ID").iloc[400:]
    for name in ("GARCH-arch", "GJR"):
        scores = experiment.results["GARCH"][name]
        assert scores["returns"]["crps_gaussian"] == pytest.approx(
            crps_gaussian(df["returns"], df[f"returns_{name}"], df[f"vol_{name}"])
        )
        assert scores["vol"]["qlike_std"] == pytest.approx(
            qlike_std(df["vol"], df[f"vol_{name}"])
        )


def test_experiment_with_an_arch_process(tmp_path):
    """An EGARCH of arch generates replications, which a GARCH forecasts."""
    egarch = ArchModel(
        vol="egarch",
        o=1,
        coef={
            "mu": 0.0,
            "omega": 0.0,
            "alpha[1]": 0.2,
            "gamma[1]": -0.1,
            "beta[1]": 0.95,
        },
        name="EGARCH",
        rg=Generator(PCG64(2)),
    )
    forecaster = ArchModel(name="GARCH-arch")
    window = {"end_index": 300}
    cfg = ExperimentConfig(
        general=General(data_path=str(tmp_path / "data")),
        generate=Stage(models=[egarch], params={"N": 320}, replications=2, seed=3),
        train=Stage(models=[forecaster], input_loaders_params=window),
        forecast=Stage(
            models=[forecaster], params={"T": 20}, input_loaders_params=window
        ),
        output=Output(metrics=[mae]),
    )
    experiment = Experiment(cfg)
    experiment.run()

    frame = experiment.results_frame()
    assert set(frame["replication"]) == {0, 1}
    assert set(frame["feature"]) == {"returns", "vol"}
    # the replications are different series
    df = experiment._output_df()
    first, second = (
        df.xs(ID, level="ID")["returns"].to_numpy() for ID in sorted(set(frame["ID"]))
    )
    assert not np.allclose(first, second)


@pytest.mark.R
def test_forecasts_of_rgarch_with_its_coefficients():
    """arch and rugarch filter the variance of a GARCH in the same way."""
    returns = _garch_returns(3000)
    rgarch = rGARCH()
    rgarch.set_data(returns)
    coef = rgarch.train().coef
    coef = {
        "mu": coef["mu"],
        "omega": coef["omega"],
        "alpha[1]": coef["alpha1"],
        "beta[1]": coef["beta1"],
    }
    expected = rgarch.forecast(5)

    model = ArchModel(coef=coef)
    model.set_data(returns)
    forecast = model.forecast(5)
    np.testing.assert_allclose(forecast["returns"], expected["returns"], rtol=1e-12)
    np.testing.assert_allclose(forecast["vol"], expected["vol"], rtol=1e-10)

    # both estimate by maximum likelihood, from different initial variances
    model.set_data(returns)
    estimate = model.train().coef
    for name, value in coef.items():
        assert estimate[name] == pytest.approx(value, abs=0.02), name


def test_without_arch(monkeypatch):
    """TSbench imports without arch, and ArchModel says how to install it."""
    monkeypatch.setitem(sys.modules, "arch", None)
    monkeypatch.setitem(sys.modules, "arch.univariate", None)
    with pytest.raises(ImportError, match=r"TSbench\[arch\]"):
        ArchModel()
