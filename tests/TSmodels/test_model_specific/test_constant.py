import numpy as np
import pytest

from TSbench.TSmodels import Constant


def test_train_keeps_one_constant_per_dimension():
    model = Constant(dim=2, constant=np.array([1.0, 10.0]))
    model.generate(5)
    model.train()
    np.testing.assert_array_equal(model.constant, [1.0, 10.0])

    model.forecast(3)
    np.testing.assert_array_equal(
        model.get_data(tstype=np.ndarray), np.tile([1.0, 10.0], (3, 1))
    )


def test_train_ignores_missing_values():
    model = Constant()
    model.set_data(np.array([1.0, np.nan, 3.0]))
    model.train()
    np.testing.assert_array_equal(model.constant, [2.0])


def test_train_needs_data_with_the_model_dimension():
    model = Constant(dim=1)
    data = Constant(dim=2).generate(5)
    model.set_data(data)
    with pytest.raises(ValueError, match="dim=1"):
        model.train()
