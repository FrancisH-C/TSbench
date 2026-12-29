"""Univariate GARCH model trained and forecast with the R package rugarch."""

from __future__ import annotations

from typing import Optional

import numpy as np

from TSbench.TSdata.data import AnyData
from TSbench.TSmodels.models import ForecastingModel
from TSbench.TSmodels.R.backend import call_r, check_backend


class rGARCH(ForecastingModel):
    """GARCH model trained and forecast with the R package rugarch.

    The returns follow

        e[t] = mu + sqrt(h[t]) z[t]
        h[t] = omega + sum_j alpha_j (e[t-j] - mu)**2 + sum_j beta_j h[t-j]

    with `z` standard normal by default. It is the model of `GARCH`, whose
    `drift`, `C`, `A` and `B` are `mu`, `omega`, `alpha` and `beta`: rGARCH
    gives an estimator and a forecast to compare the models of TSbench with.

    R runs either in the Python process, with rpy2, or in a new Rscript
    process at every call, which needs only R and works on Windows. Both need
    the R packages rugarch and jsonlite. The warnings of R, such as when
    training on fewer than 100 observations, become Python warnings.

    Args:
        q (int, optional): Number of ARCH terms (alpha). Default is `lag`.
        p (int, optional): Number of GARCH terms (beta). Default is `lag`.
        include_mean (bool): Whether the returns have a constant mean `mu`.
            Default is True.
        distribution (str): rugarch's `distribution.model`, such as "norm"
            (default) or "std".
        solver (str): rugarch's solver for `train`. Default is "hybrid".
        coef (dict[str, float], optional): Parameters to forecast with,
            without training, named as rugarch names them.
        backend ({"rpy2", "Rscript"}, optional): How to run R. Default is
            "rpy2" if it is installed, except on Windows, "Rscript" otherwise.
        **model_args: Arguments for `Model`. `dim` must be 1. The two
            entries of `feature_label` name the returns, which the model
            trains on, and the forecast standard deviation. Default is
            ["returns", "vol"], as for `GARCH`.

    Attributes:
        coef (dict[str, float]): The parameters estimated by `train`, such as
            mu, omega, alpha1 and beta1.

    Examples:
        >>> garch = GARCH(A=[0.1], B=[0.8], C=0.2, drift=0.5)
        >>> garch.generate(1000)
        >>> model = rGARCH()
        >>> model.set_data(garch.get_data())
        >>> model.train().coef
        >>> model.forecast(5)

    """

    q: int
    p: int
    include_mean: bool
    distribution: str
    solver: str
    backend: Optional[str]
    coef: dict[str, float]

    def __init__(
        self,
        q: Optional[int] = None,
        p: Optional[int] = None,
        include_mean: bool = True,
        distribution: str = "norm",
        solver: str = "hybrid",
        coef: Optional[dict[str, float]] = None,
        backend: Optional[str] = None,
        **model_args,
    ) -> None:
        super().__init__(**model_args)
        if self.dim != 1:
            raise ValueError("rGARCH is univariate: `dim` must be 1.")
        self.q = self.lag if q is None else q
        self.p = self.lag if p is None else p
        self.include_mean = include_mean
        self.distribution = distribution
        self.solver = solver
        self.backend = backend
        check_backend(backend)
        if coef is not None:
            self.coef = {name: float(value) for name, value in coef.items()}

    def set_feature_label(self, feature_label: Optional[list[str]] = None) -> None:
        if feature_label is None:
            feature_label = ["returns", "vol"]
        if len(feature_label) != 2:
            raise ValueError("Need 'feature_label' with 2 entries")
        self.feature_label = np.array(feature_label)

    def returns(self) -> np.ndarray:
        """Return the returns the model holds, without missing values."""
        returns = self.get_data(tstype=np.ndarray, features=self.feature_label[:1])
        returns = np.asarray(returns, dtype=float).ravel()
        return returns[~np.isnan(returns)]

    def _call_r(self, function: str, **args) -> dict[str, np.ndarray]:
        return call_r(
            "rGARCH.R",
            function,
            backend=self.backend,
            q=self.q,
            p=self.p,
            include_mean=self.include_mean,
            distribution=self.distribution,
            **args,
        )

    def train(self) -> "rGARCH":
        """Estimate the parameters on the returns the model holds.

        Returns:
            rGARCH: The trained model, with its parameters in `coef`.

        Raises:
            RuntimeError: If R fails, or if rugarch does not converge.

        """
        coef = self._call_r(
            "tsbench_rgarch_train", series=self.returns(), solver=self.solver
        )
        self.coef = {name: float(value[0]) for name, value in coef.items()}
        return self

    def forecast(
        self,
        T: int,
        reset_timestamp: bool = False,
        collision: str = "overwrite",
    ) -> AnyData:
        """Forecast `T` returns and standard deviations after the returns held.

        The forecast of the returns is their mean, `mu`, and that of the
        standard deviation follows the variance recursion.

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
        if not hasattr(self, "coef"):
            raise ValueError("Train the model, or give `coef`, before forecasting.")
        forecast = self._call_r(
            "tsbench_rgarch_forecast",
            series=self.returns(),
            coef=self.coef,
            n_ahead=T,
        )
        return self.set_data(
            data=[forecast["mean"].reshape(T, 1), forecast["sigma"].reshape(T, 1)],
            reset_timestamp=reset_timestamp,
            collision=collision,
        )
