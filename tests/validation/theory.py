"""Theoretical moments of the generators, and their estimates from a path.

The estimates of a long path come with a standard error from batch means: the
path is cut into batches, long compared with its dependence, whose estimates
are nearly independent.
"""

from typing import Callable

import numpy as np
from numpy.random import PCG64, Generator
from statsmodels.tsa.arima_process import arma_acovf


def generator_like(model) -> Generator:
    """A generator in the state of the model's, to draw what the model draws."""
    generator = Generator(PCG64())
    generator.bit_generator.state = model.rg.bit_generator.state
    return generator


def given_draws(z: np.ndarray) -> Callable:
    """A function of a size that returns the first draws of `z`, in that shape."""
    return lambda size: z[: np.prod(size)].reshape(size)


def arch_normal_of(z: np.ndarray):
    """The normal distribution of arch, whose simulations return the draws `z`."""
    from arch.univariate import Normal

    class GivenNormal(Normal):
        def simulate(self, _parameters):
            return given_draws(z)

    return GivenNormal()


def arma_autocovariances(ar, ma, variance: float, lags: int) -> np.ndarray:
    """Autocovariances at lags 0 to `lags` of a stationary ARMA.

    Args:
        ar, ma: Lag polynomials, leading 1 included, as ARMA takes them.
        variance: Variance of the innovations.
        lags: Last lag.

    """
    return arma_acovf(np.asarray(ar), np.asarray(ma), nobs=lags + 1, sigma2=variance)


def garch11_moments(omega: float, alpha: float, beta: float, lags: int) -> dict:
    """Moments of the returns of a GARCH(1, 1) with normal innovations.

    Bollerslev (1986) and He and Terasvirta (1999): the variance, the kurtosis,
    which needs (alpha + beta)**2 + 2 alpha**2 < 1, and the autocorrelations of
    the squared returns at lags 1 to `lags`.

    """
    persistence = alpha + beta
    rho1 = alpha * (1 - alpha * beta - beta**2) / (1 - 2 * alpha * beta - beta**2)
    return {
        "variance": omega / (1 - persistence),
        "kurtosis": 3 * (1 - persistence**2) / (1 - persistence**2 - 2 * alpha**2),
        "acf_squares": rho1 * persistence ** np.arange(lags),
    }


def autocovariances(x: np.ndarray, lags: int) -> np.ndarray:
    """Sample autocovariances of `x` at lags 0 to `lags`, around its mean."""
    x = x - x.mean()
    n = len(x)
    return np.array([x[: n - k] @ x[k:] / n for k in range(lags + 1)])


def kurtosis(x: np.ndarray) -> float:
    """Sample kurtosis of `x`, around its mean (3 for a normal sample)."""
    x = x - x.mean()
    return float(np.mean(x**4) / np.mean(x**2) ** 2)


def acf_squares(x: np.ndarray, lags: int) -> np.ndarray:
    """Sample autocorrelations of the squares of `x` at lags 1 to `lags`."""
    gamma = autocovariances(x**2, lags)
    return gamma[1:] / gamma[0]


def estimate(
    statistic: Callable[[np.ndarray], np.ndarray], x: np.ndarray, batches: int = 40
) -> tuple[np.ndarray, np.ndarray]:
    """The statistic of the whole path, and its standard error by batch means.

    Args:
        statistic: Function of a path, along its first axis.
        x: The path.
        batches: Number of batches.

    Returns:
        The statistic of `x`, and the standard deviation of the statistics of
        the batches divided by the square root of their number.

    """
    values = np.array(
        [statistic(batch) for batch in np.array_split(x, batches, axis=0)]
    )
    return np.asarray(statistic(x)), values.std(axis=0, ddof=1) / np.sqrt(batches)


def assert_close(statistic, x, expected, tolerance: float = 4.0, batches: int = 40):
    """Assert that the statistic of `x` is within `tolerance` standard errors.

    Raises:
        AssertionError: With the estimate, its standard error and the expected
            values.

    """
    value, se = estimate(statistic, x, batches)
    z = np.abs(value - np.asarray(expected)) / se
    assert np.all(z < tolerance), (
        f"estimate {value}, standard error {se}, expected {expected}: "
        f"{np.max(z):.1f} standard errors away"
    )
