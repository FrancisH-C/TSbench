"""Forecasters of the Python package sktime."""

from __future__ import annotations

import copy
import importlib
from types import ModuleType
from typing import Any, Optional

import numpy as np
import pandas as pd

from TSbench.TSdata.data import AnyData
from TSbench.TSmodels.models import ForecastingModel


def _sktime_forecasting() -> ModuleType:
    """Return the module ``sktime.forecasting.base``.

    Raises:
        ImportError: If sktime is not installed, with how to install it.

    """
    try:
        return importlib.import_module("sktime.forecasting.base")
    except ImportError as error:
        raise ImportError(
            "SktimeModel needs the package sktime: pip install 'TSbench[sktime]'."
        ) from error


class SktimeModel(ForecastingModel):
    """A forecaster of the package sktime.

    sktime gathers many forecasters behind one interface: exponential
    smoothing, ARIMA, Theta, reductions to regression and wrappers of
    statsforecast, Prophet and others. SktimeModel gives any of them to TSbench,
    to compare it with the other forecasters of an experiment.

    Each dimension of a series is forecast on its own, by a copy of the
    forecaster, from the first feature of `feature_label`. With ``std=True``,
    the model also forecasts the standard deviation of the forecast, the square
    root of the variance that ``predict_var`` gives, as the second feature: the
    forecaster must then support prediction intervals, which its tag
    ``capability:pred_int`` says.

    `train` fits the copies on the data the model holds. `forecast` forecasts
    after the latest data the model holds. When this data continues the
    training data, it keeps the parameters of the last `train` and gives the
    new observations to a copy of the fitted forecaster with
    ``update(update_params=False)``: a rolling forecast without training moves
    forward without refitting. Otherwise, such as for another series of an
    experiment, it fits a copy of the forecaster on the data held.

    Args:
        forecaster: A forecaster of sktime, such as
            ``sktime.forecasting.theta.ThetaForecaster()``. SktimeModel clones
            it, so that the forecaster given stays unfitted.
        std (bool): Whether to forecast the standard deviation too. Default is
            False.
        **model_args: Arguments for `ForecastingModel`, such as ``dim``. The
            first entry of ``feature_label`` names the forecast feature, and
            the second, with ``std=True``, its standard deviation. Default is
            ["returns"], or ["returns", "vol"] with ``std=True``.

    Raises:
        ImportError: If sktime is not installed.
        ValueError: If ``std=True`` and the forecaster has no prediction
            intervals.

    Examples:
        >>> from sktime.forecasting.exp_smoothing import ExponentialSmoothing
        >>> arma = ARMA(lag=1, ar=[0.6], ma=[0.0])
        >>> arma.generate(500)
        >>> model = SktimeModel(ExponentialSmoothing(trend="add"))
        >>> model.set_data(arma.get_data())
        >>> model.train()
        >>> model.forecast(5)

    """

    forecaster: Any
    std: bool
    fitted: list[Any]
    _train_series: list[pd.Series]

    def __init__(self, forecaster: Any, std: bool = False, **model_args) -> None:
        base = _sktime_forecasting()
        if not isinstance(forecaster, base.BaseForecaster):
            raise TypeError(
                "`forecaster` must be a forecaster of sktime, not "
                f"{type(forecaster).__name__}."
            )
        self.std = std
        if std and not forecaster.get_tag("capability:pred_int", False):
            raise ValueError(
                f"{type(forecaster).__name__} has no prediction intervals: "
                "it cannot forecast the standard deviation (`std=True`)."
            )
        self.forecaster = forecaster.clone()
        if "name" not in model_args:
            model_args["name"] = type(forecaster).__name__
        super().__init__(**model_args)

    def set_feature_label(self, feature_label: Optional[list[str]] = None) -> None:
        expected = 2 if self.std else 1
        if feature_label is None:
            feature_label = ["returns", "vol"][:expected]
        if len(feature_label) != expected:
            raise ValueError(f"Need 'feature_label' with {expected} entries")
        self.feature_label = np.array(feature_label)

    def set_data(
        self,
        data: Optional[AnyData] = None,
        reset_timestamp: bool = True,
        collision: str = "overwrite",
    ) -> AnyData:
        """Set the data of the model, as `BaseModel.set_data` does.

        With ``std=True``, data without the standard deviation, such as the
        returns alone, gets it as missing values: the model reads only the
        first feature.

        """
        if self.std and isinstance(data, pd.DataFrame) and data.size > 0:
            target, std = self.feature_label
            if target in data.columns and std not in data.columns:
                data = data.assign(**{std: np.nan})
        elif self.std and isinstance(data, np.ndarray) and data.size > 0:
            values = np.asarray(data, dtype=float).reshape(len(data), self.dim, -1)
            if values.shape[2] == 1:
                data = [values[:, :, 0], np.full((len(values), self.dim), np.nan)]
        return super().set_data(
            data=data, reset_timestamp=reset_timestamp, collision=collision
        )

    def _series(self) -> list[pd.Series]:
        """Return the first feature of each dimension, indexed by timestamp.

        Missing values at the start or the end are dropped.

        """
        values = np.asarray(
            self.get_data(tstype=np.ndarray, features=self.feature_label[:1]),
            dtype=float,
        ).reshape(-1, self.dim)
        index = pd.Index(np.asarray(self.get_timestamp(), dtype=np.int64))
        series = []
        for d in range(self.dim):
            y = pd.Series(values[:, d], index=index)
            valid = y.notna().to_numpy()
            if not valid.any():
                raise ValueError("The model holds no data to forecast from.")
            first, last = valid.argmax(), len(valid) - valid[::-1].argmax()
            series.append(y.iloc[first:last])
        return series

    def train(self) -> "SktimeModel":
        """Fit a copy of the forecaster on each dimension of the data held.

        Returns:
            SktimeModel: The trained model.

        """
        self._train_series = self._series()
        self.fitted = [self.forecaster.clone().fit(y) for y in self._train_series]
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
        fh = list(range(1, T + 1))
        mean = np.empty((T, self.dim))
        std = np.empty((T, self.dim))
        for d, (fitted, train_y, y) in enumerate(
            zip(self.fitted, self._train_series, self._series(), strict=True)
        ):
            if _continues(y, train_y):
                forecaster = copy.deepcopy(fitted)
                new = y[y.index > forecaster.cutoff[0]]
                if len(new) > 0:
                    forecaster.update(new, update_params=False)
            else:
                # another series, or one that ends before the training data
                forecaster = self.forecaster.clone().fit(y)
            mean[:, d] = np.asarray(forecaster.predict(fh=fh), dtype=float).ravel()
            if self.std:
                variance = forecaster.predict_var(fh=fh)
                std[:, d] = np.sqrt(np.asarray(variance, dtype=float).ravel())
        data = [mean, std] if self.std else mean
        return self.set_data(
            data=data, reset_timestamp=reset_timestamp, collision=collision
        )


def _continues(y: pd.Series, train_y: pd.Series) -> bool:
    """Whether the series `y` continues the training series `train_y`.

    It does when it ends at or after the end of the training data and agrees
    with it on the timestamps they share, of which there is at least one.

    """
    if y.index[-1] < train_y.index[-1]:
        return False
    common = y.index.intersection(train_y.index)
    return len(common) > 0 and np.allclose(
        y.loc[common].to_numpy(dtype=float),
        train_y.loc[common].to_numpy(dtype=float),
        equal_nan=True,
    )
