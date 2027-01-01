"""Forecasting models of the Python package statsforecast."""

from __future__ import annotations

import copy
import importlib
from statistics import NormalDist
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from TSbench.TSdata.data import AnyData
from TSbench.TSmodels.adapters._series import SeriesAdapter, continues

# the level of the interval of one standard deviation of a normal law, in %
LEVEL = 68.27


def _statsforecast_models() -> ModuleType:
    """Return the module ``statsforecast.models``.

    Raises:
        ImportError: If statsforecast is not installed, with how to install it.

    """
    try:
        return importlib.import_module("statsforecast.models")
    except ImportError as error:
        raise ImportError(
            "StatsForecastModel needs the package statsforecast: "
            "pip install 'TSbench[statsforecast]'."
        ) from error


class StatsForecastModel(SeriesAdapter):
    """A forecasting model of the package statsforecast.

    statsforecast implements statistical models with Numba, fast enough to
    fit on many series: AutoARIMA, AutoETS, AutoCES, AutoTheta, MSTL, the
    naive and seasonal naive forecasts, the moving averages, Croston and
    others. StatsForecastModel gives any of them to TSbench, to compare it with
    the other forecasters of an experiment. It does not pass exogenous
    variables.

    Each dimension of a series is forecast on its own, by a copy of the model,
    from the first feature of `feature_label`. With ``std=True``, the model
    also forecasts the standard deviation of the forecast as the second
    feature: the half-width of the 68.27 % prediction interval of
    statsforecast, divided by the quantile of the normal law. It is exact for
    the models whose intervals are normal, such as ARIMA, ETS and the naive
    forecasts, and approximate for the others, such as the simulated intervals
    of Theta or the conformal ones. The models without intervals of their own,
    such as Croston and the moving averages, need ``prediction_intervals`` to
    forecast it, such as ``ConformalIntervals(h=T)``, whose ``h`` must be the
    number of observations that `forecast` forecasts: 1 in a rolling forecast
    one step at a time.

    `train` fits the copies on the data the model holds. `forecast` forecasts
    after the latest data the model holds:

    - a model with a ``forward`` method, such as AutoARIMA, AutoETS, AutoTheta
      and Naive, keeps the parameters of the last `train` and applies them to
      the data held, whichever series it is;
    - another model, such as HistoricAverage, keeps its fit when the data held
      is its training series, and otherwise fits a copy on the data held.

    The GARCH and ARCH models of statsforecast are refused: their forecast of
    the series is one simulated path, not its conditional mean, and their
    variance after the first step depends on that path. `ArchModel` and
    `rGARCH` forecast GARCH models.

    Args:
        model: A forecasting model of statsforecast, such as
            ``statsforecast.models.AutoARIMA()``. StatsForecastModel fits
            copies of it, so that the model given stays unfitted.
        std (bool): Whether to forecast the standard deviation too. Default is
            False.
        **model_args: Arguments for `ForecastingModel`, such as ``dim``. The
            first entry of ``feature_label`` names the forecast feature, and
            the second, with ``std=True``, its standard deviation. Default is
            ["returns"], or ["returns", "vol"] with ``std=True``. The default
            ``name`` is the alias of the model.

    Raises:
        ImportError: If statsforecast is not installed.
        TypeError: If `model` is not a forecasting model of statsforecast, or
            is its GARCH or ARCH.

    Examples:
        >>> from statsforecast.models import AutoETS
        >>> arma = ARMA(lag=1, ar=[0.6], ma=[0.0])
        >>> arma.generate(500)
        >>> model = StatsForecastModel(AutoETS(), std=True)
        >>> model.set_data(arma.get_data())
        >>> model.train()
        >>> model.forecast(5)

    """

    model: Any
    fitted: list[Any]
    _train_series: list[pd.Series]

    def __init__(self, model: Any, std: bool = False, **model_args) -> None:
        models = _statsforecast_models()
        if not (hasattr(model, "fit") and hasattr(model, "forecast")) or not (
            type(model).__module__.startswith("statsforecast")
        ):
            raise TypeError(
                "`model` must be a forecasting model of statsforecast, not "
                f"{type(model).__name__}."
            )
        if isinstance(model, models.GARCH):
            raise TypeError(
                f"The {type(model).__name__} of statsforecast forecasts a "
                "simulated path, not the conditional mean: use ArchModel."
            )
        self.model = copy.deepcopy(model)
        if "name" not in model_args:
            model_args["name"] = str(getattr(model, "alias", type(model).__name__))
        super().__init__(std=std, **model_args)

    def train(self) -> "StatsForecastModel":
        """Fit a copy of the model on each dimension of the data held.

        Returns:
            StatsForecastModel: The trained model.

        """
        self._train_series = self._series()
        self.fitted = [
            copy.deepcopy(self.model).fit(y.to_numpy(dtype=float))
            for y in self._train_series
        ]
        return self

    def forecast(
        self,
        T: int,
        reset_timestamp: bool = False,
        collision: str = "overwrite",
    ) -> AnyData:
        """Forecast `T` observations after the data the model holds.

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
            ValueError: If the model is not trained, or if ``std=True`` and the
                model has no prediction intervals.

        """
        if not hasattr(self, "fitted"):
            raise ValueError("Train the model first.")
        level = [LEVEL] if self.std else None
        mean = np.empty((T, self.dim))
        std = np.empty((T, self.dim))
        for d, (fitted, train_y, y) in enumerate(
            zip(self.fitted, self._train_series, self._series(), strict=True)
        ):
            values = y.to_numpy(dtype=float)
            try:
                if hasattr(fitted, "forward"):
                    prediction = fitted.forward(y=values, h=T, level=level)
                elif continues(y, train_y) and len(y) == len(train_y):
                    prediction = fitted.predict(h=T, level=level)
                else:
                    prediction = copy.deepcopy(self.model).forecast(
                        y=values, h=T, level=level
                    )
            except Exception as error:
                if self.std and "prediction_intervals" in str(error):
                    raise ValueError(
                        f"{self.model.alias} has no prediction intervals of its "
                        "own: give it `prediction_intervals`, such as "
                        "ConformalIntervals(), to forecast the standard "
                        "deviation (`std=True`)."
                    ) from error
                raise
            mean[:, d] = np.asarray(prediction["mean"], dtype=float)
            if self.std:
                low = np.asarray(prediction[f"lo-{LEVEL}"], dtype=float)
                high = np.asarray(prediction[f"hi-{LEVEL}"], dtype=float)
                z = NormalDist().inv_cdf(0.5 + LEVEL / 200)
                std[:, d] = (high - low) / (2 * z)
        data = [mean, std] if self.std else mean
        return self.set_data(
            data=data, reset_timestamp=reset_timestamp, collision=collision
        )
