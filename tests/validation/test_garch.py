"""Validation of GARCH against arch, rugarch and the theory of GARCH(1, 1).

GARCH starts from zero returns and variances, so that its first variance is
`C`. Given the same innovations, its path is that of arch's simulation without
burn-in from the variance `C` for a GARCH(1, 1), and that of rugarch's
ugarchpath from zero returns and variances for any orders.
"""

import functools
import os

import numpy as np
import pytest
from numpy.random import PCG64, Generator

from TSbench.TSmodels import GARCH
from tests.validation.theory import (
    arch_normal_of,
    acf_squares,
    assert_close,
    garch11_moments,
    generator_like,
    kurtosis,
)

arch = pytest.importorskip("arch")

REFERENCES = os.path.join(os.path.dirname(__file__), "references.R")

# (C, A, B, drift)
GARCH11 = [
    pytest.param(0.2, [0.1], [0.8], 0.5, id="0.2-0.1-0.8"),
    pytest.param(1.0, [0.05], [0.9], 0.0, id="1-0.05-0.9"),
    pytest.param(0.5, [0.3], [0.5], -0.1, id="0.5-0.3-0.5"),
]
ORDERS = [
    pytest.param(0.2, [0.1], [0.8], 0.5, id="GARCH(1,1)"),
    pytest.param(0.1, [0.05, 0.05], [0.4, 0.4], 0.0, id="GARCH(2,2)"),
    pytest.param(0.3, [0.1, 0.05], [0.7], 0.2, id="GARCH(2,1)"),
    pytest.param(0.3, [0.1], [0.4, 0.3], 0.2, id="GARCH(1,2)"),
]


def _path_and_innovations(C, A, B, drift, N, seed=1):
    """The returns and the deviations of GARCH, and the innovations it draws."""
    model = GARCH(A=A, B=B, C=C, drift=drift, rg=Generator(PCG64(seed)))
    z = generator_like(model).standard_normal(N)
    data = model.generate(N)
    return data["returns"].to_numpy(), data["vol"].to_numpy(), z


def _arch_path(C, A, B, drift, z):
    """The simulation of arch on the innovations `z`, from the variance `C`."""
    model = arch.arch_model(None, mean="constant", vol="garch", p=len(A), q=len(B))
    model.distribution = arch_normal_of(z)
    simulation = model.simulate([drift, C, *A, *B], len(z), burn=0, initial_value_vol=C)
    return simulation["data"].to_numpy(), simulation["volatility"].to_numpy()


@pytest.mark.parametrize("C, A, B, drift", GARCH11)
def test_path_of_arch(C, A, B, drift):
    returns, vol, z = _path_and_innovations(C, A, B, drift, 2000)
    expected_returns, expected_vol = _arch_path(C, A, B, drift, z)
    np.testing.assert_allclose(returns, expected_returns, rtol=1e-12)
    np.testing.assert_allclose(vol, expected_vol, rtol=1e-12)


@pytest.mark.parametrize("C, A, B, drift", ORDERS[1:])
def test_forgets_its_start_as_arch(C, A, B, drift):
    """Other orders start otherwise than arch, then follow the same recursion.

    arch starts its first max(p, q) variances at `C`, GARCH from zero returns
    and variances: on the same innovations, the paths then meet.
    """
    returns, vol, z = _path_and_innovations(C, A, B, drift, 1000)
    expected_returns, expected_vol = _arch_path(C, A, B, drift, z)
    assert not np.allclose(vol[:5], expected_vol[:5])
    np.testing.assert_allclose(vol[300:], expected_vol[300:], rtol=1e-10)
    np.testing.assert_allclose(returns[300:], expected_returns[300:], rtol=1e-10)


@pytest.mark.R
@pytest.mark.parametrize("C, A, B, drift", ORDERS)
def test_path_of_rugarch(C, A, B, drift):
    from TSbench.TSmodels.R.backend import call_r

    returns, vol, z = _path_and_innovations(C, A, B, drift, 1000)
    expected = call_r(
        REFERENCES,
        "tsbench_validation_garch_path",
        z=z,
        mu=drift,
        omega=C,
        alpha=np.array(A),
        beta=np.array(B),
    )
    np.testing.assert_allclose(returns, expected["returns"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(vol, expected["sigma"], rtol=1e-12)


@functools.lru_cache
def _long_returns(C, a, b):
    returns, _, _ = _path_and_innovations(C, [a], [b], 0.0, 300_000, seed=2)
    # without the start from zero
    return returns[1000:]


MOMENTS = [
    pytest.param(0.2, 0.1, 0.8, id="0.2-0.1-0.8"),
    pytest.param(1.0, 0.05, 0.9, id="1-0.05-0.9"),
]


@pytest.mark.parametrize("C, a, b", MOMENTS)
def test_variance(C, a, b):
    expected = garch11_moments(C, a, b, 5)["variance"]
    assert_close(np.var, _long_returns(C, a, b), expected)


@pytest.mark.parametrize("C, a, b", MOMENTS)
def test_kurtosis(C, a, b):
    expected = garch11_moments(C, a, b, 5)["kurtosis"]
    assert_close(kurtosis, _long_returns(C, a, b), expected)


@pytest.mark.parametrize("C, a, b", MOMENTS)
def test_autocorrelations_of_the_squares(C, a, b):
    expected = garch11_moments(C, a, b, 5)["acf_squares"]
    assert_close(lambda x: acf_squares(x, 5), _long_returns(C, a, b), expected)
