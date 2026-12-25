import numpy as np

from TSbench.TSmodels import Constant


def test_default_correlation_is_identity():
    np.testing.assert_array_equal(Constant(dim=3).corr_mat.mat, np.eye(3))


def test_given_correlation_is_kept():
    mat = np.array([[1.0, 0.3], [0.3, 1.0]])
    np.testing.assert_array_equal(Constant(dim=2, corr_mat=mat).corr_mat.mat, mat)
