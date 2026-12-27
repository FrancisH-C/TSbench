import numpy as np
import pytest

from TSbench.TSdata import LoaderTSdf
from TSbench.TSmodels import Constant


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
