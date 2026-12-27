import numpy as np
import pytest
from numpy.random import PCG64, Generator

from TSbench.TSmodels import Constant
from TSbench.TSmodels.utils.corr_mat import Corr_mat


def test_default_correlation_is_identity():
    np.testing.assert_array_equal(Constant(dim=3).corr_mat.mat, np.eye(3))


def test_given_correlation_is_kept():
    mat = np.array([[1.0, 0.3], [0.3, 1.0]])
    np.testing.assert_array_equal(Constant(dim=2, corr_mat=mat).corr_mat.mat, mat)


def test_const_method():
    expected = np.full((3, 3), 0.5)
    np.fill_diagonal(expected, 1.0)
    np.testing.assert_array_equal(
        Corr_mat(dim=3, method="const", corr=0.5).mat, expected
    )


def test_specific_corr_method():
    corr_mat = Corr_mat(dim=3, method="specific_corr", indices=[(0, 2)], corr=[0.4])
    expected = np.eye(3)
    expected[0, 2] = expected[2, 0] = 0.4
    np.testing.assert_array_equal(corr_mat.mat, expected)


def test_random_method_takes_distribution_arguments():
    corr_mat = Corr_mat(
        dim=2,
        method="random",
        distribution_name="uniform",
        low=0.2,
        high=0.3,
        rg=Generator(PCG64(0)),
    )
    assert 0.2 <= corr_mat.mat[0, 1] <= 0.3


def test_function_as_method():
    corr_mat = Corr_mat(
        dim=2, method=lambda rho: np.array([[1.0, rho], [rho, 1.0]]), rho=0.3
    )
    np.testing.assert_array_equal(corr_mat.mat, [[1.0, 0.3], [0.3, 1.0]])


def test_unknown_method():
    with pytest.raises(ValueError, match="const"):
        Corr_mat(dim=2, method="constant")
