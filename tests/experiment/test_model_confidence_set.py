"""Model confidence sets of the forecasters of an experiment."""

import zlib

import numpy as np
import pytest
from numpy.random import PCG64, Generator

from TSbench.experiment import Experiment, ExperimentConfig, General, Output, Stage
from TSbench.metrics import model_confidence_set, mse
from TSbench.TSmodels import ARMA, Constant

N = 60
HOLDOUT = 20
COLUMNS = [
    "series", "replication", "ID", "feature", "model", "n",
    "mean_loss", "p_value", "included",
]


def _experiment(path, n_forecasters=3, replications=1):
    forecasters = [
        Constant(rg=Generator(PCG64(2))),
        ARMA(lag=1, rg=Generator(PCG64(3)), name="AR1"),
        ARMA(lag=2, rg=Generator(PCG64(4)), name="AR2"),
    ][:n_forecasters]
    dgp = ARMA(ar=[1, -0.5], ma=[1, 0.3], rg=Generator(PCG64(1)), name="series")
    window = {"end_index": N - HOLDOUT}
    config = ExperimentConfig(
        general=General(data_path=str(path)),
        generate=Stage(
            models=[dgp], params={"N": N}, replications=replications, seed=5
        ),
        train=Stage(models=forecasters, input_loaders_params=window),
        forecast=Stage(
            models=forecasters, params={"T": HOLDOUT}, input_loaders_params=window
        ),
        output=Output(metrics=[mse]),
    )
    return Experiment(config)


@pytest.fixture(scope="module")
def exp(tmp_path_factory):
    """An experiment with three forecasters, run once for the module."""
    exp = _experiment(tmp_path_factory.mktemp("mcs"))
    exp.run()
    return exp


def test_one_row_per_model(exp):
    table = exp.model_confidence_set(reps=200, seed=1)
    assert list(table.columns) == COLUMNS
    assert list(table["model"]) == ["Constant", "AR1", "AR2"]
    assert (table["ID"] == "series").all()
    assert (table["feature"] == "returns").all()
    assert (table["n"] == HOLDOUT).all()
    # the mean squared loss is the mean squared error
    for _, row in table.iterrows():
        assert row["mean_loss"] == pytest.approx(
            exp.results["series"][row["model"]]["returns"]["mse"]
        )


def test_included_models(exp):
    table = exp.model_confidence_set(alpha=0.25, reps=200, seed=1)
    assert table["p_value"].max() == 1
    assert (table["included"] == (table["p_value"] >= 0.25)).all()


def test_a_set_is_the_set_of_its_losses(exp):
    table = exp.model_confidence_set(statistic="max", reps=200, seed=3)
    df = exp._output_df().xs("series", level="ID").dropna()
    losses = np.column_stack([
        (df["returns"] - df[f"returns_{model}"]).to_numpy() ** 2
        for model in ["Constant", "AR1", "AR2"]
    ])
    # the seed of the set of an ID and a feature
    seed_sequence = np.random.SeedSequence(
        3, spawn_key=(zlib.crc32(b"series"), zlib.crc32(b"returns"))
    )
    expected = model_confidence_set(
        losses, statistic="max", reps=200, seed=Generator(PCG64(seed_sequence))
    )
    np.testing.assert_allclose(
        table["p_value"], expected.p_values.sort_index().to_numpy()
    )


def test_the_seed_reproduces_the_sets(exp):
    first = exp.model_confidence_set(reps=200, seed=4)
    assert first.equals(exp.model_confidence_set(reps=200, seed=4))


def test_every_replication_has_its_set(tmp_path):
    exp = _experiment(tmp_path, replications=3)
    exp.run()
    table = exp.model_confidence_set(reps=100, seed=1)
    assert len(table) == 3 * 3
    assert sorted(set(table["replication"])) == [0, 1, 2]
    assert (table.groupby("ID")["p_value"].max() == 1).all()


def test_one_forecaster_has_no_set(tmp_path):
    exp = _experiment(tmp_path, n_forecasters=1)
    exp.run()
    table = exp.model_confidence_set(reps=100, seed=1)
    assert table.empty
    assert list(table.columns) == COLUMNS


def test_no_output(tmp_path):
    table = _experiment(tmp_path).model_confidence_set()
    assert table.empty
    assert list(table.columns) == COLUMNS
