#!/usr/bin/env python
from __future__ import annotations

from typing import Optional

import numpy as np

from TSbench.TSdata.data import AnyData
from TSbench.TSmodels.models import GeneratorModel


class GARCH(GeneratorModel):
    """Generate outputs using the GARCH models within a simulation.

    Args:
        A (np.ndarray, optional): Field to specify weigths of the
            moving average process.
        B (np.ndarray, optional): Field to specify weigths of the
                autoregressive process.
        C (np.ndarray or float, optional): Field to specify constant to add to
            the generated variance. Needs to be positive definite. Default is
            the identity matrix.
        drift (float, optional): Mean of the returns. Default is 0.
        **model_args: Arguments for `models` `Model`.
            Possible keywords are `dim`, `lag` and `corr_mat`. `dim` must be 1:
            use `VEC_GARCH`, `VEC_SPD_GARCH` or `DCC_GARCH` for more.

    """

    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    drift: float

    def __init__(
        self,
        A: Optional[np.ndarray] = None,
        B: Optional[np.ndarray] = None,
        C: Optional[np.ndarray] = None,
        drift: float = 0,
        **model_args,
    ) -> None:
        super().__init__(**model_args)
        self.check_dim()

        # parameters for the model
        if self.lag is None and (A is None or B is None):
            # You need to have `lag` or (`A` and `B`)
            raise ValueError(
                "You need to give lag: Directly with `lag` or with `A` and `B`"
            )
        # if self.lag is None:
        #     p = np.size(A, 0)
        #     q = np.size(B, 0)
        #     self.lag = max(p, q)
        #     # a tester pour dim > 1

        # Initialize A and B with lag
        if A is None:
            A = self.random_weights()
        if B is None:
            B = self.random_weights()

        if self.dim == 1:
            self.A = np.array(A)
            self.B = np.array(B)
        else:
            self.A = np.array(A, ndmin=3)
            self.B = np.array(B, ndmin=3)

        # upate p, q and lag
        self.q = np.size(self.A, 0)
        self.p = np.size(self.B, 0)
        self.lag = max(self.p, self.q)

        # Initialize C and drift
        if C is None:
            C = self.corr_mat.mat
        self.C = np.array(C, dtype=float, ndmin=2)
        self.drift = drift

    def check_dim(self) -> None:
        """Check that the model is univariate.

        Raises:
            ValueError: If `dim` is not 1.

        """
        if self.dim != 1:
            raise ValueError(
                "GARCH is univariate: use VEC_GARCH, VEC_SPD_GARCH or DCC_GARCH "
                "when dim > 1."
            )

    def random_weights(self) -> np.ndarray:
        """Random weights for `A` or `B`, one entry per lag.

        The scale keeps the sum of the random weights A and B below 1, so that
        the variance does not diverge.

        Returns:
            np.ndarray : Weights of shape `(lag,)`, or `(lag, dim, dim)` if
                `dim` > 1.

        """
        scale = 2 * self.lag * self.dim
        if self.dim == 1:
            return self.rg.uniform(size=(self.lag)) / scale
        return self.rg.uniform(size=(self.lag, self.dim, self.dim)) / scale

    def set_feature_label(self, feature_label: Optional[list[str]] = None) -> None:
        if feature_label is None:
            if self.dim > 1:
                feature_label = ["returns"] + ["vol" + str(i) for i in range(self.dim)]
            else:
                feature_label = ["returns"] + ["vol"]
        if len(feature_label) != self.dim + 1:
            raise ValueError("Need 'feature_label' with `self.dim + 1` entries")
        self.feature_label = np.array(feature_label)

    def generate(
        self, N: int, reset_timestamp: bool = True, collision: str = "overwrite"
    ) -> AnyData:
        """Generate `N` values using GARCH.

        Always draws a new series, whatever the model already holds.

        Args:
            N (int): Number of observations to generate.
            reset_timestamp (bool): Whether the timestamps start at 0 (default)
                or after the last timestamp of the model's data.
            collision (str): What to do with the model's data, as in
                `TSloader.add_data`. The default, 'overwrite', replaces it.

        Returns:
            AnyData: The data of the model, which holds the generated series: the
                returns and their conditional standard deviation, "vol".
        """
        epsilon = np.zeros((N, self.dim))
        h = np.zeros((N, self.dim))  # conditional variance
        z = self.rg.standard_normal(N)

        # generate
        for t in range(0, N):
            h[t] = self.conditional_variance(epsilon, h, t)
            epsilon[t] = np.sqrt(h[t]) * z[t]

        return self.set_data(
            data=[self.drift + epsilon.reshape(N, 1), np.sqrt(h).reshape(N, 1)],
            reset_timestamp=reset_timestamp,
            collision=collision,
        )

    def conditional_forecast(self, history: np.ndarray, T: int) -> np.ndarray:
        """Optimal forecast of the next `T` observations, knowing the process.

        The forecast of the returns is their mean, `drift`, and that of "vol"
        the square root of the conditional variance expected at each horizon.
        It is exact: the history holds the conditional standard deviations.

        Args:
            history (np.ndarray): The returns and their conditional standard
                deviations, of shape `(n, 1, 2)`.
            T (int): Number of observations to forecast.

        Returns:
            np.ndarray: Of shape `(T, 1, 2)`.

        """
        history = np.asarray(history, dtype=float)
        variance = self.variance_forecast(
            history[:, 0, 0] - self.drift, history[:, 0, 1] ** 2, T
        )
        return np.stack(
            [np.full((T, 1), self.drift), np.sqrt(variance).reshape(T, 1)], axis=2
        )

    def variance_forecast(
        self, epsilon: np.ndarray, h: np.ndarray, T: int
    ) -> np.ndarray:
        """Conditional variances expected at the next `T` timestamps.

        Args:
            epsilon (np.ndarray): The errors, the returns less their mean, of
                shape `(n,)`.
            h (np.ndarray): Their conditional variances, of shape `(n,)`.
            T (int): Number of timestamps to forecast.

        Returns:
            np.ndarray: The expected conditional variances, of shape `(T,)`.

        Raises:
            ValueError: If a conditional variance that the forecast needs is
                missing, such as when the history has no "vol".

        """
        n = len(epsilon)
        lags = slice(max(n - self.lag, 0), n)
        if np.isnan(epsilon[lags]).any() or np.isnan(h[lags]).any():
            raise ValueError(
                f"The oracle of {self} needs the last returns and their "
                "conditional standard deviations, 'vol'"
            )
        # the squared errors to come are expected to be their variances
        squares = np.concatenate([np.asarray(epsilon, dtype=float) ** 2, np.zeros(T)])
        h = np.concatenate([np.asarray(h, dtype=float), np.zeros(T)])
        for t in range(n, n + T):
            h[t] = (
                self.C[0, 0]
                + sum(self.A[j] * squares[t - j - 1] for j in range(min(self.q, t)))
                + sum(self.B[j] * h[t - j - 1] for j in range(min(self.p, t)))
            )
            squares[t] = h[t]
        return h[n:]

    def conditional_variance(self, epsilon: np.ndarray, h: np.ndarray, t: int) -> float:
        """Variance at time `t` given the errors and variances before `t`.

        Args:
            epsilon (np.ndarray): Array of errors, one column.
            h (np.ndarray): Array of conditional variances, one column.
            t (int): The current time.

        Returns:
            float : Conditional variance.

        """
        return (self.C + self.generate_ma(epsilon, t) + self.generate_ar(h, t))[0, 0]

    def generate_ar(self, h: np.ndarray, t: int) -> np.ndarray:
        """Generate the GARCH autoregressive process with lagged values.

        Use up until `self.p`.

        Args:
            h (np.ndarray): Array of lagged variances dimension-wise.
            t (np.ndarray): The current time.

        Returns:
            np.ndarray : Generated autoregressive process.

        """
        y = np.zeros(1)
        for j in range(0, min(self.p, t)):
            y += np.dot(self.B[j], h[t - j - 1])
        return y

    def generate_ma(self, epsilon: np.ndarray, t: int) -> np.ndarray:
        """Generate the GARCH moving average process with lagged values.

        Use up until `self.q`.

        Args:
            epsilon (np.ndarray): Array of lagged returns dimension-wise.
            t (np.ndarray): The current time.

        Returns:
            np.ndarray : Generated moving average process.

        """
        y = np.zeros(1)
        for j in range(0, min(self.q, t)):
            y += np.dot(
                self.A[j], np.dot(epsilon[t - j - 1], np.transpose(epsilon[t - j - 1]))
            )
        return y

    def __repr__(self) -> str:
        """ARMA info and dimension."""
        name = super().__str__()
        info = "(" + str(self.q) + ", " + str(self.p) + ")"
        return name + info

    #    def __repr__(self) -> str:
    #        """GARCH info and dimension"""
    #        name = super().__str__()
    #        info = "(" + str(self.p) + ", " + str(self.q) + ")" + ", "
    #        dim = "dim = " + str(self.dim)
    #        parameters = " with parameters: " + "\nA = "  + \
    #                    str(self.A) + "\n\nB = " + \
    #            str(self.B) + "\n\nC = " + str(self.C)
    #        return name + info + dim + parameters
