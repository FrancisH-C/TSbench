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
