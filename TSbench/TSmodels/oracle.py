"""The oracle: the optimal forecast of a series whose process is known."""

from __future__ import annotations

import re
from typing import Optional

import numpy as np
import pandas as pd

from TSbench.TSdata.data import AnyData
from TSbench.TSmodels.models import ForecastingModel, GeneratorModel


class Oracle(ForecastingModel):
    """Forecast a series with the process that generated it.

    The oracle knows the generator and its parameters: its forecasts are the
    conditional means of the returns and their conditional standard deviations
    (or the Cholesky factors of the conditional covariances), given the
    history, as the generator's `conditional_forecast` computes them. No
    forecaster can do better on average, so its scores are the floor against
    which to measure the others: the loss of a forecaster less that of the
    oracle is the part of its loss that a better model could remove.

    The oracle forecasts the series of its generator only: in an experiment, a
    series whose ID is not that of the generator, or of one of its
    replications, gets missing forecasts, which the metrics leave out. Use one
    oracle per generator.

    It has nothing to learn: `train` does nothing.

    Args:
        model (GeneratorModel): The generator of the series, with its
            parameters.
        name (str, optional): Name of the oracle. Default is "Oracle-" followed
            by the name of the generator.
        **model_args: Arguments for `ForecastingModel`. `dim` and `dim_label`
            are those of the generator.

    Examples:
        >>> from TSbench.TSmodels import GARCH, Oracle
        >>> garch = GARCH(A=[0.1], B=[0.85], C=0.05)
        >>> oracle = Oracle(garch)
        >>> oracle.set_data(garch.generate(1000))
        >>> oracle.forecast(T=5)

    """

    model: GeneratorModel

    def __init__(
        self, model: GeneratorModel, name: Optional[str] = None, **model_args
    ) -> None:
        self.model = model
        model_args.setdefault("dim", model.dim)
        model_args.setdefault("dim_label", model.dim_label)
        super().__init__(name=name, **model_args)
        self._source_ID: Optional[str] = None

    def set_feature_label(self, feature_label: Optional[np.ndarray] = None) -> None:
        """Features of the forecasts: `oracle_feature_label` of the generator."""
        oracle_features = self.model.oracle_feature_label()
        if feature_label is not None and list(feature_label) != list(oracle_features):
            raise ValueError(
                f"The features of the oracle are those of its generator: "
                f"{list(oracle_features)}"
            )
        self.feature_label = oracle_features

    def __str__(self) -> str:
        """Name of the oracle."""
        if self._name is None:
            self._name = f"Oracle-{self.model}"
        return self._name

    def set_data(
        self,
        data: Optional[AnyData] = None,
        reset_timestamp: bool = True,
        collision: str = "overwrite",
    ) -> AnyData:
        """Set the history of the series, as `BaseModel.set_data` does.

        A DataFrame keeps the features of the generator, and the ID of its
        series tells whether the generator made it.

        """
        self._source_ID = None
        if isinstance(data, pd.DataFrame) and data.size > 0:
            if "ID" in (data.index.names or []):
                IDs = data.index.get_level_values("ID").unique()
                if len(IDs) == 1:
                    self._source_ID = str(IDs[0])
            generator_features = list(self.model.feature_label)
            if set(generator_features) <= set(data.columns):
                data = data[generator_features].copy()
                # the features that the generator does not have
                for feature in self.feature_label:
                    if feature not in data.columns:
                        data[feature] = np.nan
                data = data[list(self.feature_label)]
        elif isinstance(data, np.ndarray) and data.size > 0:
            # the features that the array does not have, after its own
            values = np.asarray(data, dtype=float).reshape(len(data), self.dim, -1)
            missing = len(self.feature_label) - values.shape[2]
            if missing > 0:
                values = np.concatenate(
                    [values, np.full((len(values), self.dim, missing), np.nan)], axis=2
                )
            data = [values[:, :, k] for k in range(values.shape[2])]
        return super().set_data(
            data=data, reset_timestamp=reset_timestamp, collision=collision
        )

    def generated(self, ID: Optional[str]) -> bool:
        """Whether the generator made the series `ID`.

        The generator made its own series, named after it, its replications,
        whose IDs end with "_rep" and a number, and the series it generated from
        another, whose IDs end with "_" and its name.

        Args:
            ID (str, optional): The ID of the series. None, for a series without
                ID, counts as the generator's.

        Returns:
            bool: Whether the generator made the series.

        """
        if ID is None:
            return True
        name = str(self.model)
        base = re.sub(r"_rep\d+$", "", ID)
        return base == name or base.endswith("_" + name)

    def train(self) -> "Oracle":
        """Do nothing: the oracle knows the parameters.

        Returns:
            Oracle: The oracle.

        """
        return self

    def forecast(
        self,
        T: int,
        reset_timestamp: bool = False,
        collision: str = "overwrite",
    ) -> AnyData:
        """Forecast the next `T` observations of the series, knowing its process.

        Args:
            T (int): Number of observations to forecast.
            reset_timestamp (bool): Whether the timestamps start at 0 or after
                the last timestamp of the series (default).
            collision (str): What to do with the oracle's data, as in
                `TSloader.add_data`. The default, 'overwrite', replaces it.

        Returns:
            AnyData: The data of the oracle, which holds the `T` forecasts, with
                the features `feature_label`. They are missing for a series that
                the generator did not make.

        """
        n_features = len(self.feature_label)
        if self.generated(self._source_ID):
            history = np.asarray(self.get_data(tstype=np.ndarray), dtype=float)
            history = history.reshape(len(history), self.dim, n_features)
            # the features of the generator, in its order
            history = history[:, :, : len(self.model.feature_label)]
            forecast = self.model.conditional_forecast(history, T)
        else:
            forecast = np.full((T, self.dim, n_features), np.nan)
        return super().set_data(
            data=[forecast[:, :, k] for k in range(n_features)],
            reset_timestamp=reset_timestamp,
            collision=collision,
        )
