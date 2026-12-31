"""Losses in excess of those of the oracle, in each replication."""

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
from TSbench.metrics import mae, qlike_std
from TSbench.TSmodels import ARMA, GARCH, Oracle
from TSbench.TSmodels.models import ForecastingModel

REPLICATIONS = 3


class Historical(ForecastingModel):
    """The mean and the standard deviation of the returns of the window."""

    def set_feature_label(self, feature_label=None):
        self.feature_label = np.array(feature_label or ["returns", "vol"])

    def train(self):
        returns = np.asarray(
            self.get_data(tstype=np.ndarray, features=["returns"]), dtype=float
        ).ravel()
        self.mean, self.std = np.nanmean(returns), np.nanstd(returns)
        return self

    def forecast(self, T, reset_timestamp=False, collision="overwrite"):
        return self.set_data(
            data=[np.full((T, 1), self.mean), np.full((T, 1), self.std)],
            reset_timestamp=reset_timestamp,
            collision=collision,
        )


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    garch = GARCH(A=[0.1], B=[0.85], C=0.05, rg=Generator(PCG64(1)))
    arma = ARMA(ar=[1, -0.6], ma=[1], rg=Generator(PCG64(2)))
    forecasters = [Oracle(garch), Oracle(arma), Historical(name="Historical")]
    rolling = [
        RollingWindow(axis="timestamp", train_size=40, val_size=0, test_size=1)
    ]
    exp = Experiment(
        ExperimentConfig(
            general=General(data_path=str(tmp_path_factory.mktemp("excess"))),
            generate=Stage(
                models=[garch, arma], params={"N": 60}, replications=REPLICATIONS
            ),
            train=Stage(models=forecasters, rolling=rolling),
            forecast=Stage(models=forecasters),
            output=Output(metrics={"returns": [mae], "vol": [qlike_std]}),
        )
    )
    exp.run()
    return exp


def _value(frame, ID, model, feature, metric):
    row = frame[
        (frame["ID"] == ID)
        & (frame["model"] == model)
        & (frame["feature"] == feature)
        & (frame["metric"] == metric)
    ]
    assert len(row) == 1
    return row["value"].iloc[0]


def test_excess_over_the_oracle_of_each_series(experiment):
    scores = experiment.results_frame()
    excess = experiment.excess_loss()
    # the oracles are the references, not models of their own
    assert set(excess["model"]) == {"Historical"}
    # the mae of the series of both generators, the QLIKE of those of GARCH
    assert len(excess) == 2 * REPLICATIONS + REPLICATIONS
    for row in excess.itertuples():
        oracle = "Oracle-GARCH"
        if row.ID.startswith("ARMA"):
            oracle = "Oracle-ARMA(1,0,0,dim=1)"
        assert row.reference == oracle
        expected = _value(scores, row.ID, oracle, row.feature, row.metric)
        assert row.reference_value == expected
        assert row.excess == pytest.approx(row.value - expected)


def test_ratio_is_missing_when_the_reference_loss_is_0(experiment):
    excess = experiment.excess_loss()
    vol = excess[excess["feature"] == "vol"]
    # the oracle forecasts the true volatility: its QLIKE is 0
    assert len(vol) == REPLICATIONS
    assert (vol["reference_value"].abs() < 1e-12).all()
    assert vol["ratio"].isna().all()
    returns = excess[excess["feature"] == "returns"]
    np.testing.assert_allclose(
        returns["ratio"], returns["value"] / returns["reference_value"]
    )


def test_summary_of_the_excess(experiment):
    excess = experiment.excess_loss()
    summary = experiment.excess_summary()
    for (series, model, feature, metric), row in summary.iterrows():
        values = excess[
            (excess["series"] == series)
            & (excess["model"] == model)
            & (excess["feature"] == feature)
            & (excess["metric"] == metric)
        ]
        assert row["n"] == REPLICATIONS
        assert row["mean"] == pytest.approx(values["excess"].mean())
        assert row["se"] == pytest.approx(
            values["excess"].std() / np.sqrt(REPLICATIONS)
        )
        assert row["mean_ratio"] == pytest.approx(values["ratio"].mean(), nan_ok=True)


def test_any_model_as_the_reference(experiment):
    excess = experiment.excess_loss(reference="Historical")
    assert set(excess["reference"]) == {"Historical"}
    assert set(excess["model"]) == {"Oracle-GARCH", "Oracle-ARMA(1,0,0,dim=1)"}


def test_without_oracle(experiment, monkeypatch):
    monkeypatch.setattr(
        experiment.forecast, "models", [Historical(name="Historical")]
    )
    with pytest.raises(ValueError, match="no Oracle"):
        experiment.excess_loss()
