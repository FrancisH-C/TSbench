"""Validation of ARMA against statsmodels, R and the theory of ARMA processes.

ARMA starts its recursion from zero values, as statsmodels'
arma_generate_sample does without burn-in: given the same innovations, the two
give the same path.
"""

import os

import numpy as np
import pytest
from numpy.random import PCG64, Generator
from scipy.signal import lfilter
from statsmodels.tsa.arima_process import arma_generate_sample

from TSbench.TSmodels import ARMA
from tests.validation.theory import (
    arma_autocovariances,
    assert_close,
    autocovariances,
    generator_like,
    given_draws,
)

REFERENCES = os.path.join(os.path.dirname(__file__), "references.R")

SPECIFICATIONS = [
    pytest.param([1, -0.75, 0.25], [1, 0.3], 1.0, id="ARMA(2,1)"),
    pytest.param([1, -0.9], [1], 0.5, id="AR(1)"),
    pytest.param([1], [1, 0.4, -0.3], 2.0, id="MA(2)"),
    pytest.param([1, -0.5, 0.2, -0.1], [1, 0.6, 0.3], 1.5, id="ARMA(3,2)"),
]


def _path_and_innovations(ar, ma, variance, N, seed=1, **model_args):
    """A path of ARMA, and the innovations it draws."""
    model = ARMA(
        ar=ar, ma=ma, variance=variance, rg=Generator(PCG64(seed)), **model_args
    )
    z = generator_like(model).standard_normal(size=(model.dim, N))
    model.generate(N)
    # one column per dimension
    path = np.asarray(model.get_data(tstype=np.ndarray)).reshape(N, model.dim)
    return path, z, model


@pytest.mark.parametrize("ar, ma, variance", SPECIFICATIONS)
def test_path_of_statsmodels(ar, ma, variance):
    path, z, _ = _path_and_innovations(ar, ma, variance, 1000)
    expected = arma_generate_sample(
        ar, ma, 1000, scale=np.sqrt(variance), distrvs=given_draws(z[0]), burnin=0
    )
    np.testing.assert_allclose(path.ravel(), expected, rtol=0, atol=1e-12)


def test_drift_is_added_before_the_autoregression():
    ar, ma = [1, -0.75, 0.25], [1, 0.3]
    path, z, _ = _path_and_innovations(ar, ma, 1.0, 500, drift=0.4)
    expected = arma_generate_sample(ar, ma, 500, distrvs=given_draws(z[0]), burnin=0)
    # the drift goes through the autoregression too
    expected += lfilter([1], ar, np.full(500, 0.4))
    np.testing.assert_allclose(path.ravel(), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("d", [1, 2])
def test_integrated_path(d):
    ar, ma = [1, -0.5], [1, 0.3]
    path, z, _ = _path_and_innovations(ar, ma, 1.0, 500, d=d)
    expected = arma_generate_sample(ar, ma, 500, distrvs=given_draws(z[0]), burnin=0)
    for _ in range(d):
        expected = np.cumsum(expected)
    np.testing.assert_allclose(path.ravel(), expected, rtol=1e-12, atol=1e-10)


def test_dimensions_with_correlated_innovations():
    """Each dimension is the ARMA of its own weights, on correlated innovations."""
    ar = [[1, -0.75, 0.25], [1, 0.4, 0.0]]
    ma = [[1, 0.3], [1, -0.2]]
    corr_mat = np.array([[1.0, 0.6], [0.6, 1.0]])
    path, z, _ = _path_and_innovations(
        ar, ma, 2.0, 800, dim=2, corr_mat=corr_mat
    )
    innovations = np.sqrt(2.0) * np.linalg.cholesky(corr_mat) @ z
    for k in range(2):
        expected = arma_generate_sample(
            ar[k], ma[k], 800, distrvs=given_draws(innovations[k]), burnin=0
        )
        np.testing.assert_allclose(path[:, k], expected, rtol=0, atol=1e-12)


@pytest.mark.R
@pytest.mark.parametrize("ar, ma, variance", SPECIFICATIONS)
def test_path_of_arima_sim(ar, ma, variance):
    """The path of R's stats::arima.sim, from zero initial values."""
    from TSbench.TSmodels.R.backend import call_r

    path, z, _ = _path_and_innovations(ar, ma, variance, 600)
    expected = call_r(
        REFERENCES,
        "tsbench_validation_arma_path",
        innovations=np.sqrt(variance) * z[0],
        ar=-np.array(ar[1:], dtype=float),
        ma=np.array(ma[1:], dtype=float),
    )["path"]
    np.testing.assert_allclose(path.ravel(), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("ar, ma, variance", SPECIFICATIONS)
def test_autocovariances(ar, ma, variance):
    path, _, _ = _path_and_innovations(ar, ma, variance, 200_000, seed=2)
    # without the start from zero values
    x = path[1000:, 0]
    assert_close(
        lambda x: autocovariances(x, 5),
        x,
        arma_autocovariances(ar, ma, variance, 5),
    )


def test_mean_with_drift():
    ar, ma = [1, -0.75, 0.25], [1, 0.3]
    path, _, _ = _path_and_innovations(ar, ma, 1.0, 100_000, seed=3, drift=0.4)
    # drift / (1 - 0.75 + 0.25)
    assert_close(np.mean, path[1000:, 0], 0.4 / np.sum(ar))
