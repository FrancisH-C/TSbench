"""Validation of VEC_GARCH, VEC_SPD_GARCH and DCC_GARCH.

No reference package simulates these models as TSbench defines them. They are
checked against:

- arch, when they reduce to independent GARCH(1, 1): with diagonal weights,
  and with constant identity correlations;
- their definitions, by recomputing the recursions from their outputs;
- the theory: the unconditional covariance of the diagonal VEC-GARCH, and the
  moments of their margins, which are univariate GARCH processes.
"""

import functools

import numpy as np
import pytest
from numpy.random import PCG64, Generator

from TSbench.TSmodels import DCC_GARCH, GARCH, VEC_GARCH, VEC_SPD_GARCH
from tests.validation.theory import (
    arch_normal_of,
    assert_close,
    garch11_moments,
    generator_like,
    kurtosis,
)

arch = pytest.importorskip("arch")

# weights of a bivariate diagonal VEC-GARCH(1, 1), positive semi-definite
C = np.array([[0.2, 0.05], [0.05, 0.3]])
A = np.array([[0.1, 0.08], [0.08, 0.12]])
B = np.array([[0.8, 0.7], [0.7, 0.75]])


def _arch_path(c, a, b, z):
    """The GARCH(1, 1) of arch on the innovations `z`, from the variance `c`."""
    model = arch.arch_model(None, mean="zero", vol="garch", p=1, q=1)
    model.distribution = arch_normal_of(z)
    simulation = model.simulate([c, a, b], len(z), burn=0, initial_value_vol=c)
    return simulation["data"].to_numpy(), simulation["volatility"].to_numpy()


def _generate(model, N):
    """The returns, of shape (N, dim), and the Cholesky factors of the
    conditional covariances, of shape (N, dim, dim)."""
    model.generate(N)
    data = np.asarray(model.get_data(tstype=np.ndarray)).reshape(N, model.dim, -1)
    return data[:, :, 0], data[:, :, 1:]


def _covariances(vol):
    return vol @ np.transpose(vol, (0, 2, 1))


def test_vec_garch_of_one_dimension_is_garch():
    vec = VEC_GARCH(A=[0.1], B=[0.8], C=0.2, drift=0.5, rg=Generator(PCG64(1)))
    garch = GARCH(A=[0.1], B=[0.8], C=0.2, drift=0.5, rg=Generator(PCG64(1)))
    np.testing.assert_array_equal(vec.generate(500), garch.generate(500))


def test_diagonal_vec_garch_is_independent_garch_of_arch():
    c, a, b = np.diag([0.2, 0.5]), np.diag([0.1, 0.05]), np.diag([0.8, 0.9])
    model = VEC_GARCH(A=[a], B=[b], C=c, dim=2, rg=Generator(PCG64(1)))
    z = generator_like(model).standard_normal(size=(1000, 2))
    returns, vol = _generate(model, 1000)
    for i in range(2):
        expected_returns, expected_vol = _arch_path(c[i, i], a[i, i], b[i, i], z[:, i])
        np.testing.assert_allclose(returns[:, i], expected_returns, rtol=1e-12)
        np.testing.assert_allclose(vol[:, i, i], expected_vol, rtol=1e-12)


def test_vec_garch_follows_its_recursion():
    model = VEC_GARCH(A=[A], B=[B], C=C, dim=2, rg=Generator(PCG64(2)))
    returns, vol = _generate(model, 1000)
    H = _covariances(vol)
    np.testing.assert_allclose(H[0], C)
    expected = C + A * np.einsum("ti,tj->tij", returns[:-1], returns[:-1]) + B * H[:-1]
    np.testing.assert_allclose(H[1:], expected, rtol=1e-12)
    # lower triangular factors
    assert np.all(np.triu(vol, 1) == 0)


def test_vec_spd_garch_with_positive_weights_is_vec_garch():
    spd = VEC_SPD_GARCH(A=[A], B=[B], C=C, dim=2, rg=Generator(PCG64(3)))
    vec = VEC_GARCH(A=[A], B=[B], C=C, dim=2, rg=Generator(PCG64(3)))
    np.testing.assert_allclose(_generate(spd, 500)[1], _generate(vec, 500)[1])


def test_vec_spd_garch_translates_the_diagonal_when_needed():
    """With weights that are not positive semi-definite, the symmetric part of
    the recursion gets the smallest translation of its diagonal that makes it
    positive definite, with a margin."""
    a = np.array([[0.05, 0.3], [0.3, 0.05]])
    b = np.array([[0.8, 0.4], [0.4, 0.8]])
    model = VEC_SPD_GARCH(A=[a], B=[b], C=C, dim=2, rg=Generator(PCG64(4)))
    returns, vol = _generate(model, 1000)
    H = _covariances(vol)

    J = np.empty_like(H)
    translated = 0
    for t in range(len(H)):
        J[t] = C if t == 0 else (
            C + a * np.outer(returns[t - 1], returns[t - 1]) + b * J[t - 1]
        )
        expected = (J[t] + J[t].T) / 2
        eigenvalues = np.linalg.eigvalsh(expected)
        margin = 1e-6 * np.abs(eigenvalues).max()
        if eigenvalues[0] < margin:
            expected += (margin - eigenvalues[0]) * np.eye(2)
            translated += 1
        np.testing.assert_allclose(H[t], expected, rtol=1e-10, atol=1e-12)
    # in 41 of the 1000 times
    assert translated > 0
    assert np.all(np.linalg.eigvalsh(H) > 0)


@functools.lru_cache
def _long_vec_garch():
    model = VEC_GARCH(A=[A], B=[B], C=C, dim=2, rg=Generator(PCG64(5)))
    returns, _ = _generate(model, 200_000)
    return returns[1000:]


def test_vec_garch_unconditional_covariance():
    returns = _long_vec_garch()
    expected = C / (1 - A - B)
    assert_close(lambda x: (x.T @ x / len(x)).ravel(), returns, expected.ravel())


@pytest.mark.parametrize("i", [0, 1])
def test_vec_garch_margins_are_garch(i):
    """Margin i is the GARCH(1, 1) of the diagonal entries of the weights."""
    expected = garch11_moments(C[i, i], A[i, i], B[i, i], 1)
    returns = _long_vec_garch()[:, i]
    assert_close(np.var, returns, expected["variance"])
    assert_close(kurtosis, returns, expected["kurtosis"])


# DCC-GARCH with the GARCH(1, 1) margins (C, A, B)
MARGINS = [(0.2, 0.1, 0.8), (0.5, 0.05, 0.9)]
R0 = np.array([[1.0, 0.5], [0.5, 1.0]])


def _dcc(theta1, theta2, R=R0, seed=6):
    margins = [GARCH(A=[a], B=[b], C=c) for c, a, b in MARGINS]
    return DCC_GARCH(
        dim=2,
        univariate=margins,
        R=R,
        theta1=theta1,
        theta2=theta2,
        rg=Generator(PCG64(seed)),
    )


def test_dcc_garch_with_identity_correlations_is_independent_garch_of_arch():
    model = _dcc(0.0, 0.0, R=np.eye(2))
    z = generator_like(model).standard_normal(size=(2, 1000))
    returns, vol = _generate(model, 1000)
    for i, (c, a, b) in enumerate(MARGINS):
        expected_returns, expected_vol = _arch_path(c, a, b, z[i])
        np.testing.assert_allclose(returns[:, i], expected_returns, rtol=1e-12)
        np.testing.assert_allclose(vol[:, i, i], expected_vol, rtol=1e-12)


def _dcc_recursion(returns, theta1, theta2):
    """The variances and correlations of the definition, from the returns.

    Each variance follows its GARCH(1, 1). The correlations follow Tse and Tsui
    (2002), from the correlation of the last two standardized returns:
    R[t] = (1 - theta1 - theta2) R0 + theta1 Psi[t - 1] + theta2 R[t - 1].
    """
    N = len(returns)
    h = np.empty((N, 2))
    for i, (c, a, b) in enumerate(MARGINS):
        h[0, i] = c
        for t in range(1, N):
            h[t, i] = c + a * returns[t - 1, i] ** 2 + b * h[t - 1, i]
    u = returns / np.sqrt(h)
    R = np.empty((N, 2, 2))
    R[:2] = R0
    for t in range(2, N):
        last = u[[t - 2, t - 1]]
        norms = np.sqrt((last**2).sum(axis=0))
        psi = (last.T @ last) / np.outer(norms, norms)
        R[t] = (1 - theta1 - theta2) * R0 + theta1 * psi + theta2 * R[t - 1]
    return h, R


def test_dcc_garch_follows_its_recursion():
    theta1, theta2 = 0.1, 0.6
    returns, vol = _generate(_dcc(theta1, theta2), 1000)
    h, R = _dcc_recursion(returns, theta1, theta2)
    D = np.sqrt(h)[:, :, None] * np.eye(2)
    np.testing.assert_allclose(_covariances(vol), D @ R @ D, rtol=1e-10)


@functools.lru_cache
def _long_dcc():
    theta1, theta2 = 0.1, 0.6
    returns, vol = _generate(_dcc(theta1, theta2, seed=7), 20_000)
    return returns[500:], _covariances(vol)[500:]


@pytest.mark.parametrize("i", [0, 1])
def test_dcc_garch_margins_are_garch(i):
    c, a, b = MARGINS[i]
    expected = garch11_moments(c, a, b, 1)
    returns = _long_dcc()[0][:, i]
    assert_close(np.var, returns, expected["variance"])
    assert_close(kurtosis, returns, expected["kurtosis"])


def test_dcc_garch_conditional_correlation():
    """The standardized returns have the conditional correlation R[t]."""
    returns, H = _long_dcc()
    u = returns / np.sqrt(np.diagonal(H, axis1=1, axis2=2))
    correlations = H[:, 0, 1] / np.sqrt(H[:, 0, 0] * H[:, 1, 1])
    assert_close(np.mean, u[:, 0] * u[:, 1] - correlations, 0.0)
    assert_close(np.mean, u**2, [1.0, 1.0])
