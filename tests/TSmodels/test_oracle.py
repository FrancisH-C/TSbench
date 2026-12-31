"""The oracle forecasts a series with the process that generated it."""

import numpy as np
import pytest
from numpy.random import PCG64, Generator
from statsmodels.tsa.arima.model import ARIMA

from TSbench.experiment import (
    Experiment,
    ExperimentConfig,
    General,
    Output,
    RollingWindow,
    Stage,
)
from TSbench.metrics import qlike_std
from TSbench.TSmodels import (
    ARMA,
    DCC_GARCH,
    GARCH,
    VEC_GARCH,
    VEC_SPD_GARCH,
    Constant,
    Oracle,
)


def _rg(seed):
    return Generator(PCG64(seed))


def _next_step(generator, N=300):
    """The oracle's forecast from N observations, and the observation N+1."""
    generator.generate(N + 1)
    series = generator.get_data()
    oracle = Oracle(generator)
    oracle.set_data(series.iloc[: N * generator.dim])
    forecast = oracle.forecast(T=1).to_numpy()
    return forecast, series.iloc[N * generator.dim :].to_numpy()


@pytest.mark.parametrize(
    "generator",
    [
        GARCH(A=[0.1, 0.05], B=[0.8], C=0.1, drift=0.2, rg=_rg(1)),
        VEC_GARCH(dim=2, rg=_rg(2)),
        DCC_GARCH(dim=2, rg=_rg(3)),
        DCC_GARCH(dim=3, lag=2, rg=_rg(4)),
    ],
    ids=["GARCH", "VEC-GARCH", "DCC-GARCH", "DCC-GARCH-dim3"],
)
def test_next_volatility_is_the_true_one(generator):
    # the volatility of the next step is known given the past
    forecast, actual = _next_step(generator)
    np.testing.assert_allclose(forecast[:, 1:], actual[:, 1:], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(forecast[:, 0], getattr(generator, "drift", 0.0))


def test_garch_variance_reverts_to_its_mean():
    omega, a, b = 0.1, 0.1, 0.85
    garch = GARCH(A=[a], B=[b], C=omega, rg=_rg(5))
    garch.generate(200)
    oracle = Oracle(garch)
    oracle.set_data(garch.get_data())
    variance = oracle.forecast(T=10)["vol"].to_numpy() ** 2
    # E[h(n+k)] = w + (a + b)^(k-1) (h(n+1) - w), with w the unconditional variance
    w = omega / (1 - a - b)
    expected = w + (a + b) ** np.arange(10) * (variance[0] - w)
    np.testing.assert_allclose(variance, expected, rtol=1e-12)


def test_ar_forecast_and_deviation():
    phi, drift, variance = 0.6, 0.3, 2.0
    arma = ARMA(ar=[1, -phi], ma=[1], drift=drift, variance=variance, rg=_rg(6))
    x = arma.generate(100)["returns"].to_numpy()
    oracle = Oracle(arma)
    oracle.set_data(arma.get_data())
    forecast = oracle.forecast(T=3)
    expected = []
    last = x[-1]
    for _ in range(3):
        last = drift + phi * last
        expected.append(last)
    np.testing.assert_allclose(forecast["returns"].to_numpy(), expected, rtol=1e-12)
    std = np.sqrt(variance * np.cumsum(phi ** (2 * np.arange(3))))
    np.testing.assert_allclose(forecast["vol"].to_numpy(), std, rtol=1e-12)


@pytest.mark.parametrize(
    "ar, ma, d", [([1, -0.5], [1, 0.3], 0), ([1, -0.5, 0.2], [1], 1)]
)
def test_arma_as_statsmodels_with_the_true_parameters(ar, ma, d):
    arma = ARMA(ar=ar, ma=ma, d=d, rg=_rg(7))
    x = arma.generate(600)["returns"].to_numpy()
    oracle = Oracle(arma)
    oracle.set_data(arma.get_data())
    forecast = oracle.forecast(T=4)

    p, q = len(ar) - 1, len(ma) - 1
    params = [-c for c in ar[1:]] + list(ma[1:]) + [1.0]
    result = ARIMA(x, order=(p, d, q), trend="n").filter(params)
    expected = result.get_forecast(4)
    np.testing.assert_allclose(
        forecast["returns"].to_numpy(), expected.predicted_mean, rtol=1e-8, atol=1e-8
    )
    np.testing.assert_allclose(
        forecast["vol"].to_numpy(), expected.se_mean, rtol=1e-6
    )


def test_each_dimension_of_arma_as_its_own():
    arma = ARMA(dim=2, ar=[[1, -0.5], [1, 0.2]], ma=[[1, 0.3], [1, -0.4]], rg=_rg(8))
    arma.generate(300)
    oracle = Oracle(arma)
    oracle.set_data(arma.get_data())
    forecast = oracle.forecast(T=2).to_numpy().reshape(2, 2, 2)
    for k, (ar, ma) in enumerate([([1, -0.5], [1, 0.3]), ([1, 0.2], [1, -0.4])]):
        univariate = ARMA(ar=ar, ma=ma, rg=_rg(9))
        univariate.set_data(arma.get_data(tstype=np.ndarray)[:, [k]])
        alone = Oracle(univariate)
        alone.set_data(univariate.get_data(tstype=np.ndarray))
        np.testing.assert_allclose(
            forecast[:, k, :], alone.forecast(T=2).to_numpy(), rtol=1e-12
        )


def test_arch_model_forecasts_with_its_parameters():
    pytest.importorskip("arch")
    from TSbench.TSmodels import ArchModel

    coef = {"mu": 0.0, "omega": 0.05, "alpha[1]": 0.1, "beta[1]": 0.85}
    generator = ArchModel(coef=coef, rg=_rg(10))
    forecast, actual = _next_step(generator, N=1000)
    # arch recovers the variances from a backcast, forgotten after 1000 days
    np.testing.assert_allclose(forecast[:, 1], actual[:, 1], rtol=1e-8)


def test_features_and_name():
    garch = GARCH(A=[0.1], B=[0.8], C=0.1, name="G")
    assert list(Oracle(garch).feature_label) == ["returns", "vol"]
    assert str(Oracle(garch)) == "Oracle-G"
    assert list(Oracle(ARMA(lag=1)).feature_label) == ["returns", "vol"]
    assert list(Oracle(DCC_GARCH(dim=2)).feature_label) == ["returns", "vol0", "vol1"]
    assert str(Oracle(garch, name="Truth")) == "Truth"
    with pytest.raises(ValueError, match="features of the oracle"):
        Oracle(garch, feature_label=["returns"])


def test_series_of_another_generator_gets_missing_forecasts():
    garch = GARCH(A=[0.1], B=[0.8], C=0.1, rg=_rg(11))
    other = GARCH(A=[0.2], B=[0.7], C=0.1, rg=_rg(12), name="Other")
    oracle = Oracle(garch)
    assert oracle.generated("GARCH")
    assert oracle.generated("GARCH_rep07")
    assert oracle.generated("source_GARCH_rep1")
    assert not oracle.generated("Other")
    assert not oracle.generated("GARCH-2")
    oracle.set_data(other.generate(50))
    assert np.isnan(oracle.forecast(T=2).to_numpy()).all()


def test_what_has_no_oracle():
    with pytest.raises(NotImplementedError, match="VEC_SPD_GARCH"):
        oracle = Oracle(VEC_SPD_GARCH(dim=2, rg=_rg(13)))
        oracle.set_data(oracle.model.generate(20))
        oracle.forecast(T=1)
    with pytest.raises(NotImplementedError, match="Constant"):
        constant = Constant(constant=np.array([[1.0]]))
        constant.conditional_forecast(np.zeros((3, 1, 1)), 1)
    dcc = DCC_GARCH(dim=2, rg=_rg(14))
    oracle = Oracle(dcc)
    oracle.set_data(dcc.generate(20))
    with pytest.raises(ValueError, match="one step"):
        oracle.forecast(T=2)


def test_garch_needs_the_volatility():
    garch = GARCH(A=[0.1], B=[0.8], C=0.1, rg=_rg(15))
    oracle = Oracle(garch)
    oracle.set_data(garch.generate(20)[["returns"]].to_numpy())
    with pytest.raises(ValueError, match="'vol'"):
        oracle.forecast(T=1)


def test_oracle_in_an_experiment(tmp_path):
    garch = GARCH(A=[0.1], B=[0.85], C=0.05, rg=_rg(16))
    arma = ARMA(ar=[1, -0.5], ma=[1], rg=_rg(17))
    forecasters = [Oracle(garch), Oracle(arma)]
    rolling = [
        RollingWindow(axis="timestamp", train_size=50, val_size=0, test_size=1)
    ]
    exp = Experiment(
        ExperimentConfig(
            general=General(data_path=str(tmp_path)),
            generate=Stage(models=[garch, arma], params={"N": 60}, replications=2),
            train=Stage(models=forecasters, rolling=rolling),
            forecast=Stage(models=forecasters),
            output=Output(metrics={"vol": [qlike_std]}),
        )
    )
    exp.run()
    assert sorted(exp.results) == [
        "ARMA(1,0,0,dim=1)_rep0", "ARMA(1,0,0,dim=1)_rep1", "GARCH_rep0", "GARCH_rep1"
    ]
    for ID, per_model in exp.results.items():
        # an oracle forecasts the series of its generator only, and its
        # forecast of the volatility is the true one
        if ID.startswith("GARCH"):
            assert set(per_model) == {"Oracle-GARCH"}
            assert per_model["Oracle-GARCH"]["vol"]["qlike_std"] == pytest.approx(
                0, abs=1e-12
            )
        else:
            assert per_model == {}
