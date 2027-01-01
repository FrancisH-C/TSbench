"""Helpers shared by the adapters."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from TSbench.TSdata.data import AnyData
from TSbench.TSmodels.models import ForecastingModel


class SeriesAdapter(ForecastingModel):
    """A forecaster of another package, which forecasts each dimension alone.

    It reads the first feature of `feature_label` and, with ``std=True``,
    forecasts the standard deviation of its forecast as the second.

    Args:
        std (bool): Whether to forecast the standard deviation too.
        **model_args: Arguments for `ForecastingModel`.

    """

    std: bool

    def __init__(self, std: bool = False, **model_args) -> None:
        self.std = std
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


def continues(y: pd.Series, train_y: pd.Series) -> bool:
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
