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

import numpy as np
import pytest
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
