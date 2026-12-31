"""Univariate volatility models of the Python package arch."""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any, Optional, Union

import numpy as np

from TSbench.TSdata.data import AnyData
from TSbench.TSmodels.models import Model


def _arch() -> ModuleType:
    """Return the module ``arch.univariate``.

    Raises:
        ImportError: If arch is not installed, with how to install it.

    """
    try:
        return importlib.import_module("arch.univariate")
    except ImportError as error:
        raise ImportError(
            "ArchModel needs the package arch: pip install 'TSbench[arch]'."
        ) from error


class ArchModel(Model):
    """A univariate volatility model of the package arch.

    The model is the one ``arch.arch_model`` specifies: a mean, such as a
    constant or an autoregression, a volatility process, such as GARCH,
    GJR-GARCH or EGARCH, and the distribution of the standardized residuals.
    arch estimates it, forecasts with it and simulates it. ArchModel gives
    these to TSbench, both as a forecaster to compare models with and as a
    generator of series from a known process.

    The orders follow arch:

    - ``p`` is the order of the squared residuals, with parameters
      ``alpha[1]``, ``alpha[2]``, ...;
    - ``o`` is the order of the asymmetric terms of GJR-GARCH and EGARCH,
      with parameters ``gamma[1]``, ...;
    - ``q`` is the order of the variance, with parameters ``beta[1]``, ...

    `GARCH` and `rGARCH` use the other convention: their ``q`` is the order
    of the squared residuals and their ``p`` that of the variance. The
    GARCH(1, 1) that ``GARCH(A=[a], B=[b], C=c, drift=m)`` generates is
    ``ArchModel(coef={"mu": m, "omega": c, "alpha[1]": a, "beta[1]": b})``.

    Args:
        mean (str): The mean, as arch names it: "constant" (default), "zero",
            "ar" or "har".
        lags (int or list[int]): The lags of an "ar" or "har" mean. Default
            is 0.
        vol (str): The volatility process: "garch" (default), with ``o`` for
            GJR-GARCH and ``power`` for TARCH, "egarch", "aparch", "figarch",
            "harch", "arch" or "ngarch". See ``arch.arch_model``.
        p (int): Order of the squared residuals. Default is 1.
        o (int): Order of the asymmetric terms. Default is 0.
        q (int): Order of the variance. Default is 1.
        power (float): Power of the GARCH process: 2 (default) models the
            variance, and 1 the standard deviation.
        dist (str): Distribution of the standardized residuals: "normal"
            (default), "t", "skewt" or "ged".
        coef (dict[str, float], optional): Parameters to generate and to
            forecast with, without training, named as arch names them, such as
            mu, omega, alpha[1] and beta[1]. `parameter_names` gives their
            names.
        method (str): How to forecast: "analytic" (default), "simulation" or
            "bootstrap". The forecasts of EGARCH, of a power other than 2 and
            of some other processes are analytic for one step only:
            forecasting more steps needs "simulation" or "bootstrap", with at
            least 100 observations for "bootstrap".
        simulations (int): Number of paths of a forecast by simulation or by
            bootstrap. Default is 1000.
        burn (int): Number of observations that `generate` simulates and then
            discards, so that a series does not depend on how it starts.
            Default is 500.
        fit_options (dict, optional): Arguments for the ``fit`` method of arch
            in `train`, such as ``{"options": {"maxiter": 500}}``. ``disp`` is
            "off" unless given.
        **model_args: Arguments for `Model`, such as ``rg``, which generates
            the series and the forecasts by simulation and bootstrap.
            ``dim`` must be 1. The two entries of ``feature_label`` name the
            returns, which the model trains on, and their conditional standard
            deviation. Default is ["returns", "vol"], as for `GARCH`.

    Attributes:
        coef (dict[str, float]): The parameters estimated by `train`, or given
            to the constructor.

    Raises:
        ImportError: If arch is not installed.

    Examples:
        >>> garch = GARCH(A=[0.1], B=[0.8], C=0.2, drift=0.5)
        >>> garch.generate(1000)
        >>> model = ArchModel(vol="garch", o=1, dist="t")
        >>> model.set_data(garch.get_data())
        >>> model.train().coef
        >>> model.forecast(5)

    """

    mean: str
    lags: Union[int, list[int]]
    vol: str
    p: int
    o: int
    q: int
    power: float
    dist: str
    method: str
    simulations: int
    burn: int
    fit_options: dict[str, Any]
    coef: dict[str, float]

    def __init__(
        self,
        mean: str = "constant",
        lags: Union[int, list[int]] = 0,
        vol: str = "garch",
        p: int = 1,
        o: int = 0,
        q: int = 1,
        power: float = 2.0,
        dist: str = "normal",
        coef: Optional[dict[str, float]] = None,
        method: str = "analytic",
        simulations: int = 1000,
        burn: int = 500,
        fit_options: Optional[dict[str, Any]] = None,
        **model_args,
    ) -> None:
        super().__init__(**model_args)
        if self.dim != 1:
            raise ValueError("ArchModel is univariate: `dim` must be 1.")
        self.mean = mean
        self.lags = lags
        self.vol = vol
        self.p = p
        self.o = o
        self.q = q
        self.power = power
        self.dist = dist
        if method not in ("analytic", "simulation", "bootstrap"):
            raise ValueError(
                "`method` must be 'analytic', 'simulation' or 'bootstrap', "
                f"not {method!r}."
            )
        self.method = method
        self.simulations = simulations
        self.burn = burn
        self.fit_options = {} if fit_options is None else dict(fit_options)
        # arch checks the specification
        names = self.parameter_names()
        if coef is not None:
            self.coef = _checked_coef(coef, names)

    def set_feature_label(self, feature_label: Optional[list[str]] = None) -> None:
        if feature_label is None:
            feature_label = ["returns", "vol"]
        if len(feature_label) != 2:
            raise ValueError("Need 'feature_label' with 2 entries")
        self.feature_label = np.array(feature_label)

    def arch_model(self, returns: Optional[np.ndarray] = None) -> Any:
        """Return the model of arch, on the given returns.

        Its distribution draws from the random generator of the model, ``rg``.

        Args:
            returns (np.ndarray, optional): The returns, or None to simulate.

        Returns:
            arch.univariate.base.ARCHModel: The model of arch.

        """
        model = _arch().arch_model(
            returns,
            mean=self.mean,
            lags=self.lags,
            vol=self.vol,
            p=self.p,
            o=self.o,
            q=self.q,
            power=self.power,
            dist=self.dist,
        )
        model.distribution = type(model.distribution)(seed=self.rg)
        return model

    def parameter_names(self) -> list[str]:
        """Return the names of the parameters, as `coef` names them.

        Returns:
            list[str]: The names of the parameters of the mean, of the
                volatility process and of the distribution, in this order.

        """
        model = self.arch_model()
        return [
            *model.parameter_names(),
            *model.volatility.parameter_names(),
            *model.distribution.parameter_names(),
        ]

    def returns(self) -> np.ndarray:
        """Return the returns the model holds, without missing values."""
        returns = self.get_data(tstype=np.ndarray, features=self.feature_label[:1])
        returns = np.asarray(returns, dtype=float).ravel()
        return returns[~np.isnan(returns)]

    def _params(self) -> np.ndarray:
        """Return the parameters in the order of arch.

        Raises:
            ValueError: If the model has no parameters, from `train` or `coef`.

        """
        if not hasattr(self, "coef"):
            raise ValueError("Train the model, or give `coef`, first.")
        return np.array([self.coef[name] for name in self.parameter_names()])

    def generate(
        self, N: int, reset_timestamp: bool = True, collision: str = "overwrite"
    ) -> AnyData:
        """Simulate `N` returns and their conditional standard deviations.

        The series starts after `burn` observations, which are discarded.

        Args:
            N (int): Number of observations to generate.
            reset_timestamp (bool): Whether the timestamps start at 0 (default)
                or after the last timestamp of the model's data.
            collision (str): What to do with the model's data, as in
                `TSloader.add_data`. The default, 'overwrite', replaces it.

        Returns:
            AnyData: The data of the model, which holds the generated series:
                the returns and their conditional standard deviation.

        Raises:
            ValueError: If the model has no parameters, from `train` or `coef`.

        """
        simulation = self.arch_model().simulate(self._params(), N, burn=self.burn)
        return self.set_data(
            data=[
                simulation["data"].to_numpy().reshape(N, 1),
                simulation["volatility"].to_numpy().reshape(N, 1),
            ],
            reset_timestamp=reset_timestamp,
            collision=collision,
        )

    def train(self) -> "ArchModel":
        """Estimate the parameters on the returns the model holds.

        arch estimates them by maximum likelihood. It warns when the scale of
        the returns may hinder its optimizer, such as for daily returns in
        decimals, whose variance is about 1e-4: returns in percent suit it.

        Returns:
            ArchModel: The trained model, with its parameters in `coef`.

        Raises:
            RuntimeError: If the optimizer of arch does not converge.

        """
        result = self.arch_model(self.returns()).fit(
            **{"disp": "off", **self.fit_options}
        )
        if result.convergence_flag != 0:
            raise RuntimeError(
                "arch could not estimate the parameters: "
                f"{result.optimization_result.message}"
            )
        self.coef = {name: float(value) for name, value in result.params.items()}
        return self

    def forecast(
        self,
        T: int,
        reset_timestamp: bool = False,
        collision: str = "overwrite",
    ) -> AnyData:
        """Forecast `T` returns and standard deviations after the returns held.

        The forecasts of the returns are their conditional means, and those of
        the standard deviation the square roots of the forecast variances, as
        arch computes them with `method`.

        Args:
            T (int): Number of observations to forecast.
            reset_timestamp (bool): Whether the timestamps start at 0 or after
                the last timestamp of the model's data (default).
            collision (str): What to do with the model's data, as in
                `TSloader.add_data`. The default, 'overwrite', replaces it.

        Returns:
            AnyData: The data of the model, which holds the `T` forecasts, with
                the features `feature_label`.

        Raises:
            ValueError: If the model has no parameters, from `train` or `coef`.

        """
        mean, std = self._forecast(self.returns(), T)
        return self.set_data(
            data=[mean.reshape(T, 1), std.reshape(T, 1)],
            reset_timestamp=reset_timestamp,
            collision=collision,
        )

    def conditional_forecast(self, history: np.ndarray, T: int) -> np.ndarray:
        """Optimal forecast of the next `T` observations, knowing the process.

        The forecast of `forecast` with the parameters `coef`, which generate
        the series: the conditional means of the returns and their standard
        deviations, as arch computes them with `method`. arch recovers the
        conditional variances from the returns, from a backcast of the first
        one: its error decays geometrically with the length of the history.

        Args:
            history (np.ndarray): The returns and their conditional standard
                deviations, of shape `(n, 1, 2)`. Only the returns are read.
            T (int): Number of observations to forecast.

        Returns:
            np.ndarray: Of shape `(T, 1, 2)`.

        """
        returns = np.asarray(history, dtype=float)[:, 0, 0]
        mean, std = self._forecast(returns[~np.isnan(returns)], T)
        return np.stack([mean.reshape(T, 1), std.reshape(T, 1)], axis=2)

    def _forecast(self, returns: np.ndarray, T: int) -> tuple[np.ndarray, np.ndarray]:
        """Conditional means and standard deviations of the next `T` returns.

        Args:
            returns (np.ndarray): The returns, of shape `(n,)`.
            T (int): Number of observations to forecast.

        Returns:
            tuple[np.ndarray, np.ndarray]: The means and the standard
                deviations, each of shape `(T,)`.

        """
        params = self._params()
        random_state = None
        if self.method == "bootstrap":
            # a RandomState on the generator of the model, which arch needs
            random_state = np.random.RandomState(self.rg.bit_generator)
        # the residuals and variances of the returns with these parameters
        fixed = self.arch_model(returns).fix(params)
        forecast = fixed.forecast(
            horizon=T,
            method=self.method,
            simulations=self.simulations,
            random_state=random_state,
            reindex=False,
        )
        mean = forecast.mean.to_numpy()[-1]
        std = np.sqrt(forecast.variance.to_numpy()[-1])
        return mean, std


def _checked_coef(coef: dict[str, float], names: list[str]) -> dict[str, float]:
    """Return the parameters as floats, in the order of arch.

    Raises:
        ValueError: If they are not those of the model.

    """
    missing = [name for name in names if name not in coef]
    unknown = [name for name in coef if name not in names]
    if missing or unknown:
        raise ValueError(
            f"`coef` needs the parameters {names}: missing {missing}, "
            f"unknown {unknown}."
        )
    return {name: float(coef[name]) for name in names}
