# from TSbench import models
#
# # from statsmodels.tsa.arima_process import arma_generate_sample
# #
# # import numpy as np
#
# from TSbench import models
#
# ar = np.array([1.0, 1.0])
# ma = np.array([1.0, 1.0])
#
# arma = models.ARMA(ar=ar, d=0, ma=ma)
#
# arma.rg
#
# from randomgen import Generator
#
# rg = [Generator() for _ in range(10)]
# # Advance each instance by i jumps
# for i in range(10):
#     rg[i].bit_generator.jump(i)
#
# from TSbench.utils.corr_mat import Corr_mat
# from numpy.random import Generator
#
# rg = Generator()
# rg.exponential(scale=0.1, size=1)
#
# x = Corr_mat(dim=2)
# x.mat
#
# from statsmodels.tsa.arima_process import arma_generate_sample
#
# import numpy as np
#
# from numpy.random import Generator, PCG64, MT19937, default_rng
#
# from TSbench import models
#
#
# n = 10
# seed = 2134
# ar = np.array([1.0])
# ma = np.array([1.0])
# arma_model = models.ARMA(ar=ar, d=0, ma=ma, rg=Generator(MT19937(seed)))
# # arma_model = models.ARMA(ar=ar, d=0, ma=ma, rg=default_rng(seed))
# generated = arma_model.generate(n)["returns"]
#
# np.random.seed(seed)
# sm_generated = np.transpose(np.array(arma_generate_sample(ar, ma, n), ndmin=2))
#
# # Are all points equals for the two models?
# eq = np.linalg.norm(generated - sm_generated) <= (10 ** (-1))
# # assert eq
#
# np.random.default_rng(seed)

import copy
import warnings

import numpy as np
import pytest
import statsmodels.api as sm
from numpy.random import PCG64, Generator
from scipy.signal import lfilter

from TSbench.TSmodels import ARMA


def _arma(dim=1, seed=1234):
    """ARMA(1,1) with known weights, the leading 1 of each polynomial included."""
    return ARMA(
        dim=dim,
        ar=np.tile([1.0, -0.5], (dim, 1)),
        ma=np.tile([1.0, 0.4], (dim, 1)),
        rg=Generator(PCG64(seed)),
    )


def _values(model):
    return np.asarray(model.get_data(tstype=np.ndarray)).reshape(-1, model.dim)


@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("N", [50, 100, 150])
def test_generate_ignores_previous_data(dim, N):
    """A second generation is a new series, whatever the model already holds."""
    model = _arma(dim)
    model.generate(100)
    fresh = _arma(dim)
    fresh.rg = copy.deepcopy(model.rg)

    model.generate(N)
    fresh.generate(N)

    assert _values(model).shape == (N, dim)
    np.testing.assert_allclose(_values(model), _values(fresh))


def test_generate_does_not_modify_input_data():
    """Data given to the model are left as they were."""
    model = _arma()
    df = model.generate(100).copy()
    before = df.copy()

    model.set_data(df)
    model.generate(100)

    np.testing.assert_array_equal(df.to_numpy(), before.to_numpy())


@pytest.mark.parametrize(
    "ar, ma",
    [
        ([1.0], [1.0]),
        ([1.0, -0.5], [1.0]),
        ([1.0, -0.5], [1.0, 0.4]),
        ([1.0, -0.5, 0.2], [1.0, 0.3]),
        ([1.0, -0.5], [1.0, 0.3, 0.2]),
    ],
)
def test_generate_follows_arma_recursion(ar, ma):
    """The series is the ARMA filter of the noise, as in statsmodels."""
    model = ARMA(ar=np.array(ar), ma=np.array(ma), rg=Generator(PCG64(1234)))
    noise = copy.deepcopy(model.rg).standard_normal(200)

    model.generate(200)

    np.testing.assert_allclose(_values(model)[:, 0], lfilter(ma, ar, noise))


def test_generate_uses_drift_and_variance():
    ar, ma = [1.0, -0.5], [1.0, 0.4]
    model = ARMA(
        ar=np.array(ar),
        ma=np.array(ma),
        drift=3,
        variance=0.25,
        rg=Generator(PCG64(1234)),
    )
    noise = 0.5 * copy.deepcopy(model.rg).standard_normal(200)

    model.generate(200)

    expected = lfilter(ma, ar, noise) + lfilter([1.0], ar, np.full(200, 3.0))
    np.testing.assert_allclose(_values(model)[:, 0], expected)


@pytest.mark.parametrize("d", [1, 2])
def test_generate_integrates(d):
    model = ARMA(d=d, ar=[1.0, -0.5], ma=[1.0], drift=0.1, rg=Generator(PCG64(1)))
    stationary = ARMA(ar=[1.0, -0.5], ma=[1.0], drift=0.1, rg=Generator(PCG64(1)))

    model.generate(100)
    stationary.generate(100)

    np.testing.assert_allclose(
        np.diff(_values(model)[:, 0], n=d), _values(stationary)[d:, 0]
    )


def test_generate_correlates_dimensions():
    corr = np.array([[1.0, 0.6], [0.6, 1.0]])
    model = ARMA(
        dim=2,
        ar=np.ones((2, 1)),
        ma=np.ones((2, 1)),
        corr_mat=corr,
        rg=Generator(PCG64(1234)),
    )

    model.generate(20000)

    np.testing.assert_allclose(np.cov(_values(model).T), corr, atol=0.03)


def test_order_and_weights_must_agree():
    with pytest.raises(ValueError, match="`p`=2 needs 3 weights"):
        ARMA(p=2, q=1, ar=np.array([0.75, -0.25]), ma=np.array([1.0, 0.3]))
    with pytest.raises(ValueError, match="`q`=1 needs 2 weights"):
        ARMA(p=1, q=1, ar=np.array([1.0, -0.5]), ma=np.array([0.3]))


@pytest.mark.parametrize("dim", [1, 2])
def test_train_keeps_the_warning_filters(dim):
    model = _arma(dim=dim)
    model.generate(100)
    filters = list(warnings.filters)
    model.train()
    assert warnings.filters == filters


@pytest.mark.parametrize("dim", [1, 2])
def test_forecast_uses_only_the_current_series(dim):
    model = _arma(dim=dim)
    model.generate(200)
    model.train()
    reference = copy.deepcopy(model)
    model.forecast(5)

    other = _arma(dim=dim, seed=99)
    other.generate(5)
    for m in (model, reference):
        m.set_data(other.get_data())
        m.forecast(3)

    assert model.sm_arma.nobs == 5
    np.testing.assert_allclose(_values(model), _values(reference))


@pytest.mark.parametrize("d", [1, 2])
def test_multivariate_train_and_forecast_use_d(d):
    model = ARMA(
        dim=2,
        d=d,
        ar=np.tile([1.0, -0.5], (2, 1)),
        ma=np.tile([1.0, 0.4], (2, 1)),
        drift=0.5,
        rg=Generator(PCG64(1234)),
    )
    model.generate(200)
    data = _values(model)
    model.train()
    model.forecast(4)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sm.tsa.VARMAX(np.diff(data, n=d, axis=0), order=(1, 1)).fit()
    expected = fit.forecast(4)  # of the differenced series
    for j in reversed(range(d)):
        expected = np.diff(data, n=j, axis=0)[-1] + np.cumsum(expected, axis=0)
    np.testing.assert_allclose(_values(model), expected)
