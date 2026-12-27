import copy

import numpy as np
import pytest
from numpy.random import PCG64, Generator

from TSbench.TSmodels import DCC_GARCH, GARCH, VEC_GARCH, VEC_SPD_GARCH


def _garch(a=0.1, b=0.8, c=1.0, **model_args):
    return GARCH(
        A=np.array([a]),
        B=np.array([b]),
        C=np.array([[c]]),
        rg=Generator(PCG64(1234)),
        **model_args,
    )


def _reference(noise, a, b, c):
    """GARCH(1,1): h[t] = c + a e[t-1]^2 + b h[t-1] and e[t] = sqrt(h[t]) z[t]."""
    e, h = np.zeros(len(noise)), np.zeros(len(noise))
    for t in range(len(noise)):
        h[t] = c + (a * e[t - 1] ** 2 + b * h[t - 1] if t > 0 else 0)
        e[t] = np.sqrt(h[t]) * noise[t]
    return e, np.sqrt(h)


def test_garch_follows_recursion():
    model = _garch(drift=0.5)
    noise = copy.deepcopy(model.rg).standard_normal(500)

    df = model.generate(500)

    returns, vol = _reference(noise, 0.1, 0.8, 1.0)
    np.testing.assert_allclose(df["returns"], 0.5 + returns)
    np.testing.assert_allclose(df["vol"], vol)


def test_garch_unconditional_variance():
    """The variance is c / (1 - a - b)."""
    returns = _garch(c=2.0).generate(50000)["returns"]
    np.testing.assert_allclose(returns.var(), 20, rtol=0.1)


@pytest.mark.parametrize("N", [2, 50, 100, 150])
def test_garch_ignores_previous_data(N):
    model = _garch()
    model.generate(100)
    fresh = _garch()
    fresh.rg = copy.deepcopy(model.rg)

    np.testing.assert_allclose(model.generate(N), fresh.generate(N))


@pytest.mark.parametrize("lag", [1, 3])
def test_garch_default_weights_do_not_diverge(lag):
    for seed in range(20):
        model = GARCH(lag=lag, rg=Generator(PCG64(seed)))
        assert model.A.sum() + model.B.sum() < 1
        assert model.generate(1000)["vol"].max() < 100


def _vec(model_class, **model_args):
    """Scalar VEC-GARCH(1,1): H[t] = C + 0.1 e[t-1] e[t-1]^T + 0.8 H[t-1]."""
    return model_class(
        dim=2,
        A=np.array([0.1 * np.ones((2, 2))]),
        B=np.array([0.8 * np.ones((2, 2))]),
        C=np.array([[1.0, 0.5], [0.5, 1.0]]),
        rg=Generator(PCG64(1234)),
        **model_args,
    )


def _returns(df):
    return df["returns"].to_numpy().reshape(-1, 2)


@pytest.mark.parametrize("model_class", [VEC_GARCH, VEC_SPD_GARCH])
def test_vec_garch_follows_recursion(model_class):
    model = _vec(model_class, drift=0.5)
    noise = copy.deepcopy(model.rg).standard_normal((300, 2))

    returns = _returns(model.generate(300))

    # before the first observation, returns and covariance are 0, as in GARCH
    e, H = np.zeros(2), np.zeros((2, 2))
    for t in range(300):
        H = model.C + 0.1 * np.outer(e, e) + 0.8 * H
        e = np.linalg.cholesky(H) @ noise[t]
        np.testing.assert_allclose(returns[t], 0.5 + e)


def test_vec_garch_is_entrywise():
    """Each entry of H follows its own GARCH recursion: A and B act entrywise."""
    A = np.array([[[0.1, 0.02], [0.02, 0.2]]])
    B = np.array([[[0.8, 0.3], [0.3, 0.6]]])
    C = np.array([[1.0, 0.2], [0.2, 2.0]])
    model = VEC_GARCH(dim=2, A=A, B=B, C=C, rg=Generator(PCG64(1234)))
    noise = copy.deepcopy(model.rg).standard_normal((100, 2))

    returns = _returns(model.generate(100))

    e, H = np.zeros(2), np.zeros((2, 2))
    for t in range(100):
        H = C + A[0] * np.outer(e, e) + B[0] * H
        e = np.linalg.cholesky(H) @ noise[t]
        np.testing.assert_allclose(returns[t], e)


@pytest.mark.parametrize("dim", [2, 3, 5])
@pytest.mark.parametrize("lag", [1, 3])
def test_vec_garch_default_weights_keep_covariance_positive_definite(dim, lag):
    """Default weights used to make the covariance indefinite most of the time."""
    for seed in range(10):
        model = VEC_GARCH(dim=dim, lag=lag, rg=Generator(PCG64(seed)))
        for W in (*model.A, *model.B):
            np.testing.assert_allclose(W, W.T)
            assert np.linalg.eigvalsh(W)[0] >= -1e-12
        assert (model.A.sum(axis=0) + model.B.sum(axis=0) < 1).all()

        returns = _returns_dim(model.generate(1000), dim)
        assert np.isfinite(returns).all()
        # the first `lag` returns used to be exactly 0
        assert (returns[:lag] != 0).all()


def _returns_dim(df, dim):
    return df["returns"].to_numpy().reshape(-1, dim)


@pytest.mark.parametrize(
    "weights",
    [
        {"A": np.array([[[0.1, 0.3], [0.3, 0.1]]])},  # indefinite
        {"B": np.array([[[0.5, 0.1], [0.2, 0.5]]])},  # not symmetric
        {"C": np.array([[1.0, 2.0], [2.0, 1.0]])},  # indefinite
    ],
)
def test_vec_garch_rejects_weights_without_positive_definite_covariance(weights):
    with pytest.raises(ValueError, match="VEC_SPD_GARCH"):
        VEC_GARCH(dim=2, lag=1, rg=Generator(PCG64(0)), **weights)
    model = VEC_SPD_GARCH(dim=2, lag=1, rg=Generator(PCG64(0)), **weights)
    assert np.isfinite(model.generate(200).to_numpy()).all()


@pytest.mark.parametrize("model_class", [VEC_GARCH, VEC_SPD_GARCH])
def test_vec_garch_unconditional_covariance(model_class):
    """The covariance is C / (1 - 0.1 - 0.8)."""
    returns = _returns(_vec(model_class).generate(50000))
    np.testing.assert_allclose(np.cov(returns.T), [[10, 5], [5, 10]], rtol=0.15)


@pytest.mark.parametrize("dim", [2, 3, 5])
def test_vec_spd_garch_accepts_any_weights(dim):
    for seed in range(5):
        rg = Generator(PCG64(seed))
        weights = rg.uniform(-0.3, 0.3, size=(2, 1, dim, dim))
        model = VEC_SPD_GARCH(dim=dim, A=weights[0], B=weights[1], rg=rg)
        assert np.isfinite(model.generate(500).to_numpy()).all()


def _dcc(R, **model_args):
    return DCC_GARCH(
        dim=2,
        univariate=[_garch(0.1, 0.8, 1.0), _garch(0.2, 0.5, 2.0)],
        R=np.array(R),
        rg=Generator(PCG64(1234)),
        **model_args,
    )


def test_dcc_garch_with_independent_dimensions():
    """Without correlation, each dimension is its univariate GARCH."""
    model = _dcc(np.eye(2), theta1=0, theta2=0)
    noise = copy.deepcopy(model.rg).standard_normal((2, 300))

    returns = _returns(model.generate(300))

    np.testing.assert_allclose(returns[:, 0], _reference(noise[0], 0.1, 0.8, 1.0)[0])
    np.testing.assert_allclose(returns[:, 1], _reference(noise[1], 0.2, 0.5, 2.0)[0])


def test_dcc_garch_moments():
    """Variances are those of the univariate GARCH, correlation is close to R."""
    model = _dcc([[1.0, 0.6], [0.6, 1.0]], theta1=0, theta2=0)
    returns = _returns(model.generate(30000))
    np.testing.assert_allclose(returns.var(axis=0), [10, 2 / 0.3], rtol=0.15)
    np.testing.assert_allclose(np.corrcoef(returns.T)[0, 1], 0.6, atol=0.05)


def test_dcc_garch_updates_correlation():
    """R[t] = (1 - theta1 - theta2) R + theta1 Psi[t-1] + theta2 R[t-1]."""
    R0 = np.array([[1.0, 0.6], [0.6, 1.0]])
    model = _dcc(R0, theta1=0.1, theta2=0.7)
    df = model.generate(100)
    returns = _returns(df)
    factors = df.iloc[:, 1:].to_numpy().reshape(100, 2, 2)
    H = np.array([f @ f.T for f in factors])
    sd = np.sqrt(np.array([np.diag(h) for h in H]))
    u = returns / sd

    R = R0
    for t in range(100):
        if t >= 2:
            w = u[t - 2 : t]
            psi = (w.T @ w) / np.outer(*2 * [np.linalg.norm(w, axis=0)])
            R = 0.2 * R0 + 0.1 * psi + 0.7 * R
        np.testing.assert_allclose(H[t] / np.outer(sd[t], sd[t]), R)
    np.testing.assert_array_equal(model.R, R0)


def test_dcc_garch_is_reproducible():
    for dim in (2, 4):
        first, second = (
            DCC_GARCH(dim=dim, lag=2, rg=Generator(PCG64(5))).generate(200)
            for _ in range(2)
        )
        np.testing.assert_array_equal(first, second)


def test_garch_accepts_a_scalar_c():
    scalar = GARCH(
        A=np.array([0.1]), B=np.array([0.8]), C=1.0, rg=Generator(PCG64(1234))
    )
    scalar.generate(20)
    matrix = _garch()
    matrix.generate(20)
    np.testing.assert_array_equal(
        scalar.get_data(tstype=np.ndarray), matrix.get_data(tstype=np.ndarray)
    )


def test_garch_is_univariate():
    with pytest.raises(ValueError, match="VEC_GARCH"):
        GARCH(dim=2)
