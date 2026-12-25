import copy

import numpy as np
import pytest
from numpy.random import PCG64, Generator

from TSbench.TSmodels import GARCH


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
