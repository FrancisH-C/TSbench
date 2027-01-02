"""The models and the pipeline of the case study, in examples/case_study."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.random import PCG64, Generator

from tests.validation.theory import generator_like
from TSbench.TSmodels import DCC_GARCH, GARCH, Oracle

arch = pytest.importorskip("arch")

CASE_STUDY = Path(__file__).parents[2] / "examples" / "case_study"
MARGINS = [(0.02, 0.08, 0.90), (0.05, 0.05, 0.93)]
R0 = np.array([[1.0, 0.5], [0.5, 1.0]])


@pytest.fixture
def case_study(monkeypatch):
    """The modules ``models`` and ``run`` of the case study."""
    monkeypatch.syspath_prepend(str(CASE_STUDY))
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(variable, "1")
    for name in ("models", "run"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield importlib.import_module("models"), importlib.import_module("run")
    for name in ("models", "run"):
        sys.modules.pop(name, None)


def _dcc(theta1, theta2, rg):
    return DCC_GARCH(
        dim=2,
        univariate=[GARCH(A=[a], B=[b], C=c) for c, a, b in MARGINS],
        R=R0,
        theta1=theta1,
        theta2=theta2,
        rg=rg,
    )


@pytest.mark.parametrize("theta", [(0.0, 0.0), (0.05, 0.93)])
def test_portfolio_of_the_dcc(case_study, theta):
    """The portfolio, its volatility and the correlation of the DCC path."""
    models, _ = case_study
    N = 300
    portfolio = models.DCCPortfolio(
        MARGINS, R0, *theta, weights=(0.3, 0.7), burn=0, rg=Generator(PCG64(5))
    )
    # the generator of the portfolio, as its constructor leaves it
    dcc = _dcc(*theta, rg=generator_like(portfolio))
    df = portfolio.generate(N)

    dcc.generate(N)
    data = np.asarray(dcc.get_data(tstype=np.ndarray)).reshape(N, 2, -1)
    returns, L = data[:, :, 0], data[:, :, 1:]
    H = L @ np.transpose(L, (0, 2, 1))
    w = np.array([0.3, 0.7])

    np.testing.assert_allclose(df["r1"], returns[:, 0])
    np.testing.assert_allclose(df["r2"], returns[:, 1])
    np.testing.assert_allclose(df["returns"], returns @ w)
    np.testing.assert_allclose(df["vol"] ** 2, np.einsum("i,tij,j->t", w, H, w))
    np.testing.assert_allclose(
        df["corr"], H[:, 0, 1] / np.sqrt(H[:, 0, 0] * H[:, 1, 1])
    )
    np.testing.assert_allclose(df["vol1"] ** 2, H[:, 0, 0])
    np.testing.assert_allclose(df["vol2"] ** 2, H[:, 1, 1])
    if theta == (0.0, 0.0):
        np.testing.assert_allclose(df["corr"], 0.5)


@pytest.mark.parametrize("theta", [(0.0, 0.0), (0.05, 0.93)])
def test_oracle_of_the_portfolio(case_study, theta):
    """The oracle forecasts the next volatility and correlation exactly."""
    models, _ = case_study
    portfolio = models.DCCPortfolio(
        MARGINS, R0, *theta, weights=(0.3, 0.7), rg=Generator(PCG64(8))
    )
    df = portfolio.generate(200)
    oracle = Oracle(portfolio)
    for t in (2, 50, 199):
        oracle.set_data(df.iloc[:t])
        forecast = oracle.forecast(1).iloc[0]
        for feature in ("vol", "corr", "vol1", "vol2"):
            assert forecast[feature] == pytest.approx(df[feature].iloc[t], rel=1e-12)
        assert (forecast[["returns", "r1", "r2"]] == 0).all()
    with pytest.raises(ValueError, match="one step"):
        oracle.forecast(2)


def test_burn_discards_the_start(case_study):
    models, _ = case_study
    theta = (0.05, 0.93)
    burnt = models.DCCPortfolio(MARGINS, R0, *theta, burn=100, rg=Generator(PCG64(2)))
    full = models.DCCPortfolio(MARGINS, R0, *theta, burn=0, rg=Generator(PCG64(2)))
    np.testing.assert_allclose(
        burnt.generate(50).to_numpy(), full.generate(150).to_numpy()[100:]
    )


def test_ccc_forecast(case_study):
    """The variance of the portfolio from the GARCH of the assets of arch."""
    models, _ = case_study
    portfolio = models.DCCPortfolio(MARGINS, R0, 0.0, 0.0, rg=Generator(PCG64(3)))
    df = portfolio.generate(800)
    ccc = models.CCC(weights=(0.5, 0.5))
    ccc.set_data(df)
    ccc.train()
    forecast = ccc.forecast(3)

    stds, residuals = [], []
    for feature in ("r1", "r2"):
        result = arch.arch_model(df[feature].to_numpy()).fit(disp="off")
        residuals.append(result.std_resid)
        stds.append(np.sqrt(result.forecast(horizon=3).variance.to_numpy()[-1]))
    rho = np.corrcoef(residuals)[0, 1]
    variance = 0.25 * stds[0] ** 2 + 0.25 * stds[1] ** 2 + 0.5 * rho * stds[0] * stds[1]
    np.testing.assert_allclose(forecast["vol"], np.sqrt(variance), rtol=1e-6)
    np.testing.assert_allclose(forecast["corr"], rho, rtol=1e-6)
    np.testing.assert_allclose(forecast["vol1"], stds[0], rtol=1e-6)
    np.testing.assert_allclose(forecast["vol2"], stds[1], rtol=1e-6)
    assert 0.4 < rho < 0.6


def test_riskmetrics_smooths_the_squared_returns(case_study):
    models, _ = case_study
    returns = Generator(PCG64(4)).standard_normal(500)
    model = models.RiskMetrics()
    model.set_data(data=[returns.reshape(-1, 1), np.full((500, 1), np.nan)])
    model.train()
    forecast = model.forecast(1)

    fixed = arch.arch_model(returns, mean="Zero").fix([0.0, 0.06, 0.94])
    sigma2 = fixed.conditional_volatility[-1] ** 2
    expected = np.sqrt(0.06 * returns[-1] ** 2 + 0.94 * sigma2)
    np.testing.assert_allclose(forecast["vol"], expected)
    assert model.coef == {"omega": 0.0, "alpha[1]": 0.06, "beta[1]": 0.94}


def test_robust_arch_model_keeps_its_parameters(case_study, monkeypatch):
    models, _ = case_study
    returns = Generator(PCG64(6)).standard_normal(500)
    model = models.RobustArchModel()
    model.set_data(data=[returns.reshape(-1, 1), np.full((500, 1), np.nan)])
    model.train()
    coef = dict(model.coef)

    def fail(_self):
        raise RuntimeError("arch could not estimate the parameters")

    monkeypatch.setattr(models.ArchModel, "train", fail)
    model.train()
    assert model.coef == coef
    assert model.failures == 1
    with pytest.raises(RuntimeError):
        models.RobustArchModel().train()


def test_pipeline(case_study, tmp_path, monkeypatch):
    """A block of the study, of two replications of 300 days, forecasting 3."""
    _, run = case_study
    monkeypatch.setattr(run, "TRAIN", 300)
    results = run.run_block(0, 2, 3, tmp_path, tmp_path / "blocks")

    metrics = results["metrics"]
    assert set(metrics["series"]) == {"Constant", "Dynamic"}
    assert set(metrics["replication"]) == {0, 1}
    assert set(metrics["model"]) == {*run.MODELS, run.ORACLE}
    assert len(metrics) == 2 * 2 * (len(run.MODELS) + 1) * 4
    assert np.isfinite(metrics["value"]).all()
    # the oracle forecasts the true variance
    oracle = metrics.query("model == 'Oracle' and metric == 'qlike_std'")
    np.testing.assert_allclose(oracle["value"], 0, atol=1e-12)
    # every forecaster minus the oracle of its series, for every metric
    excess = results["excess"]
    assert len(excess) == 2 * 2 * len(run.MODELS) * 4
    assert set(excess["reference"]) == {run.ORACLE}
    np.testing.assert_allclose(
        excess["excess"], excess["value"] - excess["reference_value"]
    )
    # every forecaster against the CCC, for both targets, and against the
    # oracle, for the squared return
    tests = results["comparisons"]
    assert len(tests) == 2 * 2 * (2 * (len(run.MODELS) - 1) + len(run.MODELS))
    against_oracle = tests[tests["baseline"] == run.ORACLE]
    assert set(against_oracle["target"]) == {"squared return"}
    assert set(against_oracle["model"]) == set(run.MODELS)
    assert set(tests["n"]) == {3}
    assert len(results["mcs"]) == 2 * 2 * 2 * len(run.MODELS)
    # the first replication of each series
    paths = results["paths"]
    assert len(paths) == 2 * 3
    assert set(paths["timestamp"]) == {300, 301, 302}
    # 2 series of 2 replications, estimated on 3 days; the CCC has two assets
    failures = results["failures"].set_index("model")
    assert failures.loc["GARCH", "estimations"] == 12
    assert failures.loc["CCC", "estimations"] == 24

    # saved, so that a run that stops does not do the block again
    saved = run.load_block(tmp_path / "blocks", 0)
    assert set(saved) == set(results)
    for name, frame in results.items():
        assert len(saved[name]) == len(frame)
