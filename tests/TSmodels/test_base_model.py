import numpy as np
import pytest
from numpy.random import PCG64, Generator

from TSbench.TSdata import LoaderTSdf
from TSbench.TSmodels import ARMA, GARCH, VEC_GARCH, Constant


@pytest.fixture(autouse=True)
def _in_tmp_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def test_model_keeps_given_loader(tmp_path):
    loader = LoaderTSdf(path=str(tmp_path / "given"), datatype="x")
    model = Constant(constant=np.array([2.0]), loader=loader)
    model.generate(5)

    assert model.loader is loader
    values = loader.get_df(IDs=str(model)).to_numpy().ravel()
    np.testing.assert_array_equal(values, np.full(5, 2.0))


def test_model_keeps_its_data_in_memory(tmp_path):
    stale = LoaderTSdf(path="data/", datatype="Simulated")
    stale.add_data(np.zeros(3), ID="Constant")
    stale.write()
    files = sorted(p.name for p in (tmp_path / "data").iterdir())

    model = Constant(constant=np.array([2.0]))
    assert model.get_data().empty
    model.generate(5)

    assert sorted(p.name for p in (tmp_path / "data").iterdir()) == files
    np.testing.assert_array_equal(
        model.get_data(tstype=np.ndarray).ravel(), np.full(5, 2.0)
    )


def test_model_creates_no_directory(tmp_path):
    Constant().generate(3)
    assert list(tmp_path.iterdir()) == []


def test_register_data_uses_given_feature_label():
    model = Constant(constant=np.array([1.0]))
    model.generate(3)
    loader = LoaderTSdf(path=None, datatype="x")

    model.register_data(loader, feature_label=np.array(["mine"]))
    model.register_data(
        loader, feature_label=np.array(["mine"]), append_to_feature="forecast"
    )

    assert sorted(loader.df.columns) == ["mine", "mine_forecast"]


@pytest.mark.parametrize(
    "make_model",
    [
        lambda: Constant(dim=2),
        lambda: ARMA(lag=2),
        lambda: ARMA(
            dim=2,
            d=1,
            ar=[[1.0, -0.5], [1.0, 0.2]],
            ma=[[1.0, 0.4], [1.0, 0.1]],
            drift=0.3,
            variance=2.0,
            corr_mat=np.array([[1.0, 0.5], [0.5, 1.0]]),
        ),
        lambda: GARCH(lag=2),
        lambda: VEC_GARCH(dim=2),
    ],
    ids=["Constant", "ARMA", "ARMA-dim2", "GARCH", "VEC_GARCH"],
)
def test_json_reload_rebuilds_the_model(make_model):
    model = make_model()
    model.save_model("model.json")
    loaded = type(model).load_model("model.json")

    assert str(loaded) == str(model)
    series = []
    for m in (model, loaded):
        m.set_random_generator(Generator(PCG64(0)))
        m.generate(50)
        series.append(m.get_data(tstype=np.ndarray))
    np.testing.assert_allclose(series[1], series[0])


def test_arma_params_rebuild_the_model():
    model = ARMA(ar=[1.0, -0.75, 0.25], ma=[1.0, 0.3])
    rebuilt = ARMA(**model.params())
    np.testing.assert_array_equal(rebuilt.ar, model.ar)
    np.testing.assert_array_equal(rebuilt.ma, model.ma)


def _timestamps(model):
    return model.get_data().index.get_level_values("timestamp").tolist()


def test_set_data_keeps_the_timestamps_of_a_dataframe():
    source = Constant(constant=np.array([1.0]))
    source.generate(5)
    df = source.get_data().rename(index=lambda t: t + 100, level="timestamp")

    model = Constant(constant=np.array([2.0]))
    model.set_data(df, reset_timestamp=True)
    assert _timestamps(model) == [100, 101, 102, 103, 104]
    model.forecast(2)
    assert _timestamps(model) == [105, 106]


def test_set_data_keeps_the_features_of_the_model():
    """A model takes a series with more features than its own, and keeps its
    features by name, whatever their order."""
    garch = GARCH(A=[0.1], B=[0.8], C=0.2, rg=Generator(PCG64(1)))
    df = garch.generate(20)
    df["other"] = 1.0

    model = Constant()
    model.set_data(df)
    assert list(model.get_data().columns) == ["returns"]
    np.testing.assert_array_equal(model.get_data()["returns"], df["returns"])
    model.train()
    assert model.constant == pytest.approx(df["returns"].mean())

    reordered = GARCH(A=[0.1], B=[0.8], C=0.2, feature_label=["vol", "returns"])
    reordered.set_data(df)
    np.testing.assert_array_equal(reordered.get_data()["vol"], df["vol"])
    np.testing.assert_array_equal(reordered.get_data()["returns"], df["returns"])


def test_set_data_renames_other_features():
    """A series without the features of the model takes its names."""
    source = Constant(constant=np.array([1.0]), feature_label=["x"])
    model = Constant(constant=np.array([2.0]))
    model.set_data(source.generate(3))
    assert list(model.get_data().columns) == ["returns"]


def test_set_data_resets_the_timestamps_of_an_array():
    model = Constant(constant=np.array([2.0]))
    model.set_data(np.ones(3))
    model.set_data(np.ones(2), reset_timestamp=False)
    assert _timestamps(model) == [3, 4]
    model.set_data(np.ones(2))
    assert _timestamps(model) == [0, 1]
