"""Constant model."""

from __future__ import annotations

from typing import Optional

import numpy as np

from TSbench.TSdata.data import AnyData
from TSbench.TSmodels.models import Model


class Constant(Model):
    """A simple constant model.

    Args:
        constant (np.ndarray, optional): The value generated at every timestamp,
            in each of the `dim` dimensions. Default is drawn uniformly in
            [0, 1), for each dimension.
        **model_args: Arguments for `Model`, such as `dim`.

    """

    def __init__(self, constant: Optional[np.ndarray] = None, **model_args) -> None:
        super().__init__(**model_args)
        if constant is None:
            constant = self.rg.uniform(low=0, high=1, size=self.dim)
        self.constant = constant

    def generate(
        self, N: int, reset_timestamp: bool = True, collision: str = "overwrite"
    ) -> AnyData:
        """Generate `N` observations equal to the constants.

        Args:
            N (int): Number of observations to generate.
            reset_timestamp (bool): Whether the timestamps start at 0 (default)
                or after the last timestamp of the model's data.
            collision (str): What to do with the model's data, as in
                `TSloader.add_data`. The default, 'overwrite', replaces it.

        Returns:
            AnyData: The data of the model, which holds the generated series.

        """
        return self.set_data(
            data=self.constant * np.ones((N, self.dim)),
            reset_timestamp=reset_timestamp,
            collision=collision,
        )

    def train(self) -> "Constant":
        """Train the model on the data it holds.

        The constant of each dimension is the mean of its observations.

        Returns:
            Constant: Trained Constant model.

        Raises:
            ValueError: If the data does not have `dim` dimensions.

        """
        data = np.asarray(self.get_data(tstype=np.ndarray), dtype=float)
        # (timestamps, dimensions, features)
        data = data.reshape(len(data), data.shape[1] if data.ndim > 1 else 1, -1)
        if data.shape[1] != self.dim:
            raise ValueError(
                f"The model has dim={self.dim}, but its data has "
                f"{data.shape[1]} dimensions."
            )
        self.constant = np.nanmean(data, axis=(0, 2))
        return self

    def forecast(
        self,
        T: int,
        reset_timestamp: bool = False,
        collision: str = "overwrite",
    ) -> AnyData:
        """Forecast `T` observations equal to the constants.

        Args:
            T (int): Number of observations to forecast.
            reset_timestamp (bool): Whether the timestamps start at 0 or after
                the last timestamp of the model's data (default).
            collision (str): What to do with the model's data, as in
                `TSloader.add_data`. The default, 'overwrite', replaces it.

        Returns:
            AnyData: The data of the model, which holds the `T` forecasts.
        """
        return self.set_data(
            data=self.constant * np.ones((T, self.dim)),
            reset_timestamp=reset_timestamp,
            collision=collision,
        )
