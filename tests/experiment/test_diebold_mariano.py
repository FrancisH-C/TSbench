"""Diebold-Mariano tests between the forecasters of an experiment."""

import numpy as np
import pytest
from numpy.random import PCG64, Generator

from TSbench.experiment import (
    Experiment,
    ExperimentConfig,
    General,
    Output,
    RollingWindow,
    Stage,
)
from TSbench.metrics import diebold_mariano, mae
from TSbench.TSmodels import ARMA, Constant

N = 40
HOLDOUT = 10
COLUMNS = [
    "series", "replication", "ID", "feature", "model_1", "model_2",
    "n", "mean_difference", "statistic", "p_value",
]


def _forecasters(dim=1):
    return [
        Constant(dim=dim, rg=Generator(PCG64(2))),
        ARMA(dim=dim, lag=1, rg=Generator(PCG64(3)), name="AR1"),
        ARMA(dim=dim, lag=2, rg=Generator(PCG64(4)), name="AR2"),
    ]


def _experiment(path, dim=1, replications=1, rolling=None, forecasters=None):
    forecasters = forecasters or _forecasters(dim)
    dgp = ARMA(dim=dim, lag=1, rg=Generator(PCG64(1)), name="series")
    window = {} if rolling else {"end_index": N - HOLDOUT}
    config = ExperimentConfig(
        general=General(data_path=str(path)),
        generate=Stage(
            models=[dgp], params={"N": N}, replications=replications, seed=7
        ),
        train=Stage(
            models=forecasters, input_loaders_params=window, rolling=rolling
        ),
        forecast=Stage(
            models=forecasters,
            params={} if rolling else {"T": HOLDOUT},
            input_loaders_params=window,
        ),
        output=Output(metrics=[mae]),
    )
    return Experiment(config)


def _forecasts(exp, ID, model):
    """The actual values and the forecasts of ``model``, where known."""
    df = exp._output_df().xs(ID, level="ID")[["returns", f"returns_{model}"]]
    wide = df.unstack("dim").dropna()
    return wide["returns"].to_numpy(), wide[f"returns_{model}"].to_numpy()


@pytest.fixture(scope="module")
def exp(tmp_path_factory):
    """An experiment with three forecasters, run once for the module."""
    exp = _experiment(tmp_path_factory.mktemp("pairs"))
    exp.run()
    return exp


class TestPairs:
    def test_every_pair_in_the_order_of_the_forecast_stage(self, exp):
        table = exp.diebold_mariano()
        assert list(table.columns) == COLUMNS
        assert table[["model_1", "model_2"]].to_numpy().tolist() == [
            ["Constant", "AR1"], ["Constant", "AR2"], ["AR1", "AR2"],
        ]
        assert (table["ID"] == "series").all()
        assert (table["feature"] == "returns").all()
        assert (table["n"] == HOLDOUT).all()

    def test_a_row_is_the_test_of_its_forecasts(self, exp):
        row = exp.diebold_mariano(loss="absolute", h=2).iloc[0]
        y_true, constant = _forecasts(exp, "series", "Constant")
        _, ar1 = _forecasts(exp, "series", "AR1")
        expected = diebold_mariano(y_true, constant, ar1, loss="absolute", h=2)
        assert row["statistic"] == pytest.approx(expected.statistic)
        assert row["p_value"] == pytest.approx(expected.p_value)
        assert row["mean_difference"] == pytest.approx(expected.mean_difference)

    def test_baseline(self, exp):
        table = exp.diebold_mariano(baseline="AR2")
        assert table[["model_1", "model_2"]].to_numpy().tolist() == [
            ["Constant", "AR2"], ["AR1", "AR2"],
        ]
        every_pair = exp.diebold_mariano()
        assert table.iloc[1]["statistic"] == every_pair.iloc[2]["statistic"]

    def test_the_baseline_must_be_a_forecaster(self, exp):
        with pytest.raises(ValueError, match="baseline"):
            exp.diebold_mariano(baseline="ARMA")

    def test_too_few_timestamps_for_h(self, exp):
        table = exp.diebold_mariano(h=HOLDOUT)
        assert (table["n"] == HOLDOUT).all()
        assert table[["mean_difference", "statistic", "p_value"]].isna().all().all()


def test_dimensions_average_their_losses(tmp_path):
    exp = _experiment(tmp_path, dim=2)
    exp.run()
    row = exp.diebold_mariano(variance="bartlett", h=3).iloc[0]
    y_true, constant = _forecasts(exp, "series", "Constant")
    _, ar1 = _forecasts(exp, "series", "AR1")
    assert y_true.shape == (HOLDOUT, 2)
    expected = diebold_mariano(y_true, constant, ar1, h=3, variance="bartlett")
    assert row["n"] == HOLDOUT
    assert row["statistic"] == pytest.approx(expected.statistic)
    d = ((y_true - constant) ** 2 - (y_true - ar1) ** 2).mean(axis=1)
    assert row["mean_difference"] == pytest.approx(d.mean())


def test_every_replication_is_tested(tmp_path):
    exp = _experiment(tmp_path, replications=3)
    exp.run()
    table = exp.diebold_mariano(baseline="Constant")
    assert len(table) == 3 * 2
    assert (table["series"] == "series").all()
    assert sorted(set(table["replication"])) == [0, 1, 2]
    assert sorted(set(table["ID"])) == ["series_rep0", "series_rep1", "series_rep2"]


def test_rolling_one_step_forecasts(tmp_path):
    rolling = [
        RollingWindow(
            axis="timestamp", train_size=25, val_size=0, test_size=1,
            expanding=True,
        )
    ]
    forecasters = _forecasters()[:2]
    exp = _experiment(tmp_path, rolling=rolling, forecasters=forecasters)
    exp.run()
    table = exp.diebold_mariano()
    assert len(table) == 1
    # one forecast for every timestamp after the first training window
    assert table.iloc[0]["n"] == N - 25
    assert np.isfinite(table.iloc[0]["statistic"])


def test_no_output(tmp_path):
    table = _experiment(tmp_path).diebold_mariano()
    assert table.empty
    assert list(table.columns) == COLUMNS
