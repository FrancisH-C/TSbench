"""Monte Carlo replications of the generation stage."""

import numpy as np
import pytest
from numpy.random import PCG64, Generator

from TSbench.experiment import Experiment, ExperimentConfig, General, Output, Stage
from TSbench.metrics import mae, rmse
from TSbench.TSdata import LoaderTSdf
from TSbench.TSmodels import ARMA, GARCH, Constant

N = 30
HOLDOUT = 5


def _arma(name="series", seed=1):
    return ARMA(ar=[1, -0.5], ma=[1, 0.3], rg=Generator(PCG64(seed)), name=name)


def _experiment(
    path, dgps, replications=1, seed=None, forecasters=(), id_wise=False,
    metrics=(mae,),
):
    window = {"end_index": N - HOLDOUT}
    config = ExperimentConfig(
        general=General(data_path=str(path)),
        generate=Stage(
            models=list(dgps),
            params={"N": N},
            replications=replications,
            seed=seed,
            id_wise=id_wise,
        ),
        train=Stage(models=list(forecasters), input_loaders_params=window),
        forecast=Stage(
            models=list(forecasters),
            params={"T": HOLDOUT},
            input_loaders_params=window,
        ),
        output=Output(metrics=list(metrics)),
    )
    return Experiment(config)


def _series(path):
    """The generated returns, by ID, read from disk."""
    loader = LoaderTSdf(path=str(path), datatype="simulated")
    df = loader.get_df()
    return {
        ID: df.xs(ID, level="ID")["returns"].to_numpy() for ID in loader.get_IDs()
    }


class TestReplicationIDs:
    def test_each_replication_is_a_series_of_its_own(self, tmp_path):
        _experiment(tmp_path, [_arma()], replications=3).run()
        series = _series(tmp_path)
        assert sorted(series) == ["series_rep0", "series_rep1", "series_rep2"]
        assert all(len(values) == N for values in series.values())
        assert not np.allclose(series["series_rep0"], series["series_rep1"])
        assert not np.allclose(series["series_rep1"], series["series_rep2"])

    def test_the_index_is_zero_padded(self, tmp_path):
        _experiment(tmp_path, [_arma()], replications=12).run()
        assert sorted(_series(tmp_path)) == [f"series_rep{k:02d}" for k in range(12)]

    def test_one_replication_keeps_the_id_and_the_series(self, tmp_path):
        _experiment(tmp_path, [_arma(seed=7)]).run()
        expected = _arma(seed=7).generate(N)["returns"].to_numpy()
        series = _series(tmp_path)
        assert list(series) == ["series"]
        np.testing.assert_array_equal(series["series"], expected)

    def test_id_wise_replications(self, tmp_path):
        loader = LoaderTSdf(path=str(tmp_path), datatype="simulated")
        for ID in ("a", "b"):
            source = Constant(name=ID)
            source.generate(N)
            source.register_data(loader)
        loader.write()

        _experiment(tmp_path, [_arma()], replications=2, seed=3, id_wise=True).run()
        series = _series(tmp_path)
        assert sorted(series) == [
            "a", "a_series_rep0", "a_series_rep1",
            "b", "b_series_rep0", "b_series_rep1",
        ]
        # the seed depends on the source ID
        assert not np.allclose(series["a_series_rep0"], series["b_series_rep0"])


class TestSeed:
    def test_the_seed_reproduces_the_replications(self, tmp_path):
        _experiment(tmp_path / "first", [_arma(seed=1)], 3, seed=42).run()
        _experiment(tmp_path / "second", [_arma(seed=2)], 3, seed=42).run()
        _experiment(tmp_path / "other", [_arma(seed=1)], 3, seed=43).run()
        first = _series(tmp_path / "first")
        second = _series(tmp_path / "second")
        other = _series(tmp_path / "other")
        for ID in first:
            # the seed of the experiment replaces the generator of the model
            np.testing.assert_array_equal(first[ID], second[ID])
            assert not np.allclose(first[ID], other[ID])

    def test_a_replication_depends_neither_on_their_number_nor_on_other_models(
        self, tmp_path
    ):
        _experiment(tmp_path / "three", [_arma()], 3, seed=5).run()
        garch = GARCH(name="other", rg=Generator(PCG64(9)))
        _experiment(tmp_path / "eight", [garch, _arma()], 8, seed=5).run()
        three = _series(tmp_path / "three")
        eight = _series(tmp_path / "eight")
        for k in range(3):
            ID = f"series_rep{k}"
            np.testing.assert_array_equal(three[ID], eight[ID])

    def test_without_seed_the_replications_follow_the_generator_of_the_model(
        self, tmp_path
    ):
        _experiment(tmp_path, [_arma(seed=11)], replications=2).run()
        model = _arma(seed=11)
        first = model.generate(N)["returns"].to_numpy()
        second = model.generate(N)["returns"].to_numpy()
        series = _series(tmp_path)
        np.testing.assert_array_equal(series["series_rep0"], first)
        np.testing.assert_array_equal(series["series_rep1"], second)

    def test_the_model_gets_its_generator_back(self, tmp_path):
        dgp = _arma()
        rg = dgp.rg
        _experiment(tmp_path, [dgp], replications=3, seed=1).run()
        assert dgp.rg is rg


class TestResults:
    def _run(self, tmp_path, replications):
        forecasters = [
            Constant(rg=Generator(PCG64(2))),
            ARMA(lag=1, rg=Generator(PCG64(3))),
        ]
        exp = _experiment(
            tmp_path, [_arma()], replications, seed=8,
            forecasters=forecasters, metrics=(mae, rmse),
        )
        exp.run()
        return exp

    def test_results_frame(self, tmp_path):
        exp = self._run(tmp_path, replications=4)
        frame = exp.results_frame()
        assert list(frame.columns) == [
            "series", "replication", "ID", "model", "feature", "metric", "value",
        ]
        assert len(frame) == 4 * 2 * 2
        assert set(frame["series"]) == {"series"}
        assert sorted(set(frame["replication"])) == [0, 1, 2, 3]
        assert set(frame["metric"]) == {"mae", "rmse"}
        assert set(frame["feature"]) == {"returns"}
        row = frame.iloc[0]
        assert row["value"] == (
            exp.results[row["ID"]][row["model"]][row["feature"]][row["metric"]]
        )

    def test_summary(self, tmp_path):
        exp = self._run(tmp_path, replications=4)
        summary = exp.summary()
        frame = exp.results_frame()
        assert summary.index.names == ["series", "model", "feature", "metric"]
        assert list(summary.columns) == ["n", "mean", "std", "se"]
        assert len(summary) == 2 * 2
        for (series, model, feature, metric), row in summary.iterrows():
            values = frame.loc[
                (frame["series"] == series)
                & (frame["model"] == model)
                & (frame["feature"] == feature)
                & (frame["metric"] == metric),
                "value",
            ].to_numpy()
            assert row["n"] == 4
            assert row["mean"] == pytest.approx(values.mean())
            assert row["std"] == pytest.approx(values.std(ddof=1))
            assert row["se"] == pytest.approx(values.std(ddof=1) / 2)

    def test_summary_of_one_replication(self, tmp_path):
        summary = self._run(tmp_path, replications=1).summary()
        assert (summary["n"] == 1).all()
        assert summary["std"].isna().all()

    def test_a_source_id_is_not_taken_for_a_replication(self, tmp_path):
        exp = _experiment(tmp_path, [_arma()], replications=2)
        assert exp._split_replication_ID("series_rep1") == ("series", 1)
        assert exp._split_replication_ID("prices_rep1") == ("prices_rep1", 0)
        assert exp._split_replication_ID("series_rep7") == ("series_rep7", 0)

    def test_no_results(self, tmp_path):
        exp = _experiment(tmp_path, [_arma()], replications=2)
        assert exp.results_frame().empty
        assert exp.summary().empty


class TestConfig:
    @pytest.mark.parametrize("replications", [0, -1, 1.5, True, "2"])
    def test_replications_must_be_a_positive_integer(self, replications):
        with pytest.raises(ValueError, match="replications"):
            Stage(replications=replications)

    @pytest.mark.parametrize("seed", [-1, 1.5, True, "1"])
    def test_seed_must_be_none_or_a_nonnegative_integer(self, seed):
        with pytest.raises(ValueError, match="seed"):
            Stage(seed=seed)

    @pytest.mark.parametrize("stage", ["train", "forecast"])
    @pytest.mark.parametrize("option", [{"replications": 2}, {"seed": 1}])
    def test_only_the_generate_stage_replicates(self, stage, option):
        with pytest.raises(ValueError, match="generate stage only"):
            ExperimentConfig(**{stage: Stage(**option)})
