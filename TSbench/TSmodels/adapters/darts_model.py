"""Forecasting models of the Python package Darts."""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from TSbench.TSdata.data import AnyData
from TSbench.TSmodels.adapters._series import SeriesAdapter, continues


def _darts() -> ModuleType:
    """Return the module ``darts``.

    Raises:
        ImportError: If Darts is not installed, with how to install it.

    """
    try:
        return importlib.import_module("darts")
    except ImportError as error:
        raise ImportError(
            "DartsModel needs the package Darts: pip install 'TSbench[darts]'."
        ) from error


class DartsModel(SeriesAdapter):
    """A forecasting model of the package Darts.

    Darts gathers statistical models, such as exponential smoothing, ARIMA and
    Theta, regression models on lagged values, such as
    ``LinearRegressionModel`` or LightGBM, and neural networks, such as N-BEATS
    and TFT. DartsModel gives any of them to TSbench, to compare it with the
    other forecasters of an experiment.

    Each dimension of a series is forecast on its own, by a copy of the model,
    from the first feature of `feature_label`. With ``std=True``, the model
    also forecasts the standard deviation of the forecast as the second
    feature: the standard deviation of ``num_samples`` paths drawn from the
    probabilistic forecast of Darts. The forecast itself is always the point
    forecast of Darts, such as the median of a quantile regression. The model must
    then be probabilistic, which ``supports_probabilistic_prediction`` says,
    such as a regression model with a ``likelihood``.

    `train` fits the copies on the data the model holds. `forecast` forecasts
    after the latest data the model holds:

    - a model that forecasts any series with its parameters, which
      ``supports_transferable_series_prediction`` says, such as ARIMA, the
      regression models and the neural networks, keeps the parameters of the
      last `train` and forecasts from the data held, whichever series it is;
    - another model, such as exponential smoothing, forecasts only after its
      training series: it keeps its fit when the data held is that series, and
      otherwise fits a copy on the data held.

    Args:
        model: A forecasting model of Darts, such as
            ``darts.models.ExponentialSmoothing()``. DartsModel fits copies of
            it, so that the model given stays unfitted.
        std (bool): Whether to forecast the standard deviation too. Default is
            False.
        num_samples (int): Number of paths drawn for the standard deviation.
            Default is 1000.
        **model_args: Arguments for `ForecastingModel`, such as ``dim``. The
            first entry of ``feature_label`` names the forecast feature, and
            the second, with ``std=True``, its standard deviation. Default is
            ["returns"], or ["returns", "vol"] with ``std=True``.

    Raises:
        ImportError: If Darts is not installed.
        TypeError: If `model` is not a forecasting model of Darts.
        ValueError: If ``std=True`` and the model is not probabilistic.

    Examples:
        >>> from darts.models import ExponentialSmoothing
        >>> arma = ARMA(lag=1, ar=[0.6], ma=[0.0])
        >>> arma.generate(500)
        >>> model = DartsModel(ExponentialSmoothing())
        >>> model.set_data(arma.get_data())
        >>> model.train()
        >>> model.forecast(5)

    """

    model: Any
    num_samples: int
    fitted: list[Any]
    _train_series: list[pd.Series]

    def __init__(
        self, model: Any, std: bool = False, num_samples: int = 1000, **model_args
    ) -> None:
        darts = _darts()
        base = importlib.import_module("darts.models.forecasting.forecasting_model")
        if not isinstance(model, base.ForecastingModel):
            raise TypeError(
                "`model` must be a forecasting model of Darts, not "
                f"{type(model).__name__}."
            )
        if std and not model.supports_probabilistic_prediction:
            raise ValueError(
                f"{type(model).__name__} is not probabilistic: it cannot "
                "forecast the standard deviation (`std=True`)."
            )
        self._timeseries = darts.TimeSeries
        self.model = model.untrained_model()
        self.num_samples = num_samples
        if "name" not in model_args:
            model_args["name"] = type(model).__name__
        super().__init__(std=std, **model_args)

    def _timeseries_of(self, y: pd.Series) -> Any:
        """Return the series as a TimeSeries of Darts, on its timestamps."""
        start = int(y.index[0])
        index = pd.RangeIndex(start, start + len(y))
        return self._timeseries.from_times_and_values(index, y.to_numpy())

    def train(self) -> "DartsModel":
        """Fit a copy of the model on each dimension of the data held.

        Returns:
            DartsModel: The trained model.

        """
        self._train_series = self._series()
        self.fitted = [
            self.model.untrained_model().fit(self._timeseries_of(y))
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
            ValueError: If the model is not trained.

        """
        if not hasattr(self, "fitted"):
            raise ValueError("Train the model first.")
        mean = np.empty((T, self.dim))
        std = np.empty((T, self.dim))
        for d, (fitted, train_y, y) in enumerate(
            zip(self.fitted, self._train_series, self._series(), strict=True)
        ):
            options: dict[str, Any] = {}
            if fitted.supports_transferable_series_prediction:
                options["series"] = self._timeseries_of(y)
            elif not (continues(y, train_y) and len(y) == len(train_y)):
                fitted = self.model.untrained_model().fit(self._timeseries_of(y))
            prediction = fitted.predict(T, **options)
            mean[:, d] = np.asarray(prediction.values(), dtype=float).ravel()
            if self.std:
                samples = fitted.predict(T, num_samples=self.num_samples, **options)
                # (T, 1, samples)
                paths = np.asarray(samples.all_values(), dtype=float)[:, 0, :]
                std[:, d] = paths.std(axis=1, ddof=1)
        data = [mean, std] if self.std else mean
        return self.set_data(
            data=data, reset_timestamp=reset_timestamp, collision=collision
        )
