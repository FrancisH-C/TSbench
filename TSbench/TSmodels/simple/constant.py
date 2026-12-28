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
        """Generate `T` values using Constant.

        Args:
            T (int): Number of observations to generate.

        Returns:
            np.ndarray: returns

        """
        return self.set_data(
            data=self.constant * np.ones((N, self.dim)),
            reset_timestamp=reset_timestamp,
            collision=collision,
        )

    def train(self) -> "Constant":
        """Train model using `data` as the trainning set.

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
        """Forecast a data.

        Knowing `data` forecast `T` values.

        Args:
            data (np.ndarray): Input data.
            T (int): Number of forward forecast.

        Returns:
            dict[str, np.ndarray]: Possible {key :value} outputs
                - {"returns" : np.ndarray of returns}
        """
        return self.set_data(
            data=self.constant * np.ones((T, self.dim)),
            reset_timestamp=reset_timestamp,
            collision=collision,
        )
