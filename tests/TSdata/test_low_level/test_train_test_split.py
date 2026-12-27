import numpy as np
import pytest

from TSbench.TSdata import LoaderTSdf


def _timestamps(df):
    return df.index.get_level_values("timestamp").unique().tolist()


def _loader(path, dim=1, IDs=("a",), T=10):
    loader = LoaderTSdf(path=str(path), datatype="simulated")
    dim_label = np.array([str(k) for k in range(dim)])
    for ID in IDs:
        loader.add_data(np.arange(T * dim, dtype=float).reshape(T, dim), ID=ID,
                        dim_label=dim_label)
    return loader


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("IDs", [("a",), ("a", "b")])
def test_train_test_split_splits_timestamps(tmp_path, dim, IDs):
    """The split used to count rows (T x dim x IDs) and to drop one timestamp."""
    train, test = _loader(tmp_path, dim=dim, IDs=IDs).train_test_split(train_size=0.7)

    assert _timestamps(train) == list(range(7))
    assert _timestamps(test) == [7, 8, 9]
    # every ID and dimension is on both sides
    for df in (train, test):
        assert df.index.get_level_values("ID").unique().tolist() == list(IDs)
        assert df.index.get_level_values("dim").nunique() == dim
    assert len(train) + len(test) == 10 * dim * len(IDs)


def test_train_test_split_rounding(tmp_path):
    loader = _loader(tmp_path, T=9)
    assert len(loader.train_test_split(train_size=0.5)[0]) == 4
    assert len(loader.train_test_split(train_size=0.5, rounding="after")[0]) == 5
