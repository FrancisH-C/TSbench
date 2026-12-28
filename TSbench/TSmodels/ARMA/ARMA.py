"""ARMA model."""

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional

import numpy as np
import statsmodels.api as sm
from scipy.special import comb
from statsmodels.tsa.arima.model import ARIMA

from TSbench.TSdata.data import AnyData
from TSbench.TSmodels.models import Model


class ARMA(Model):
    """Generate outputs using the ARIMA models within a simulation.

    The weights are those of the lag polynomials, leading 1 included, as in
    `statsmodels`. For x[t] = 0.75 x[t-1] - 0.25 x[t-2] + z[t] + 0.3 z[t-1], use
    `ar=[1, -0.75, 0.25]` and `ma=[1, 0.3]`.

    Args:
        p (int): Lag for the autoregressive process.
        d (int): Specifies how many times to difference the timeseries.
                 Default is 0.
        q (int): Lag for the moving average process.
        ar (np.ndarray): Field to specify weigths of the autoregressive process.
        ma (np.ndarray): Field to specify weigths of the moving average process.
        drift (float): Constant added at each step of the recursion, before
            integration if `d` > 0. Default is 0.
        variance (float): Variance of the noise. Default is 1.
        **model_args: Arguments for `Model`. `corr_mat` is the correlation of the
            noise between dimensions.

    Examples:
        >>> from TSbench.models import ARMA
        >>> arma_model = ARMA(lag=2, dim=2)
        >>> arma_model.generate(T)

    """

    p: int
    d: int
    q: int
    ar: np.ndarray
    ma: np.ndarray
    drift: float

    def __init__(
        self,
        p: Optional[int] = None,
        d: int = 0,
        q: Optional[int] = None,
        ar: Optional[np.ndarray] = None,
        ma: Optional[np.ndarray] = None,
        drift: float = 0,
        variance: float = 1,
        **model_args,
    ) -> None:
        """Initialize ARMA."""
        super().__init__(**model_args)
        if self.lag is None and (
            (p is None and ar is None) or (q is None and ma is None)
        ):
            # You need to have `lag` or ((`p` or `ar`) and (`q` or `ma`))").
            raise ValueError(
                "You need to give lag : \n1. Directly with `lag` \n"
                "2. For the AR process with `ar` or `p` "
                "and for the MA process with `ma` or `q`"
            )

        for name, order, weights in (("p", p, ar), ("q", q, ma)):
            if order is not None and weights is not None:
                if np.array(weights, ndmin=2).shape[1] != order + 1:
                    raise ValueError(
                        f"`{name}`={order} needs {order + 1} weights per dimension, "
                        "the leading 1 included"
                    )

        # Initialize with lag
        if p is None:
            p = self.lag
        if q is None:
            q = self.lag

        # Initialize AR with p
        if ar is None:
            ar = (
                self.rg.uniform(low=-1, high=0, size=(self.dim, p)) / p
            )  # (np.arange(p) + 1)
            ar = np.array(ar, ndmin=2)
            ar = np.hstack((np.ones((self.dim, 1)), ar))

        # Initialize MA with q
        if ma is None:
            ma = (
                self.rg.uniform(low=-1, high=0, size=(self.dim, q)) / q
            )  # (np.arange(p) + 1)
            ma = np.array(ma, ndmin=2)
            ma = np.hstack((np.ones((self.dim, 1)), ma))

        self.ar = np.array(ar, ndmin=2)
        self.ar[:, 1:] = -self.ar[:, 1:]
        self.ma = np.array(ma, ndmin=2)
        self.p = np.size(self.ar, 1) - 1
        self.q = np.size(self.ma, 1) - 1

        # upadte lag to reflect model's info
        self.lag = max(self.p, self.q)

        # other parameters
        self.d = d
        self.sigma = self.corr_mat.mat
        self.drift = drift
        self.variance = variance

    def generate(
        self, N: int, reset_timestamp: bool = True, collision: str = "overwrite"
    ) -> AnyData:
        """Generate `N` values using ARMA.

        Always draws a new series: observations already held by the model are
        neither read nor modified, only replaced according to `collision`.

        Args:
            N (int): Number of observations to generate.

        Returns:
            np.ndarray: returns
        """
        x = np.zeros((self.dim, N))

        # random noise
        z = self.rg.standard_normal(size=(self.dim, N))
        z = np.sqrt(self.variance) * (np.linalg.cholesky(self.sigma) @ z)

        # x[:, 0] = z[:, 0]
        # initialize MA
        for t in range(0, self.q + 1):
            for k in range(0, self.dim):
                x[k, t] += self.flipped_dot(self.ma[k, 0 : t + 1], z[k, 0 : t + 1])

        # generate MA
        for t in range(self.q + 1, N):
            for k in range(0, self.dim):
                x[k, t] += self.flipped_dot(self.ma[k, :], z[k, t - self.q : t + 1])
        # x = z

        x += self.drift

        # `ar[:, 0]` is 1, so the products below already include x[:, t]
        # initialize AR
        for t in range(1, self.p + 1):
            for k in range(0, self.dim):
                x[k, t] = self.flipped_dot(self.ar[k, 0 : t + 1], x[k, 0 : t + 1])

        # generate AR
        for t in range(self.p + 1, N):
            x[:, t] = self.flipped_dot_dimension_wise(
                self.ar[:, :], x[:, t - self.p : t + 1]
            )  # x_{t-i-j}

        # the recursion above is that of the series differenced `d` times
        for _ in range(self.d):
            x = np.cumsum(x, axis=1)

        return self.set_data(
            data=np.transpose(x), reset_timestamp=reset_timestamp, collision=collision
        )

    def flipped_dot_dimension_wise(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Calculate the dot product of two vectors.

        For every dimension, the second vector is flipped which means
        that the entry are read from right to left.

        Args:
            a (np.ndarray): First array.
            b (np.ndarray): Second array, with entry to flip for each dimension.

        Returns:
            np.ndarray : Flipped dot product dimension-wise.

        """
        y = np.zeros(self.dim)
        for dim in range(0, self.dim):
            y[dim] = np.dot(a[dim, :], b[dim, ::-1])
        return y

    def flipped_dot(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Calculate the dot product of two vectors.

        The second vector is flipped which means that the entry are read
        from right to left.

        Args:
            a (np.ndarray): First array.
            b (np.ndarray): Second array, with entry to flip.

        Returns:
            np.ndarray : Flipped dot product.

        """
        return np.dot(a, b[::-1])

    def generate_ar(self, x: np.ndarray, t: int) -> np.ndarray:
        """Generate the autoregressive process with lagged values up until `self.p`.

        Args:
            x (np.ndarray): Array of lagged values dimension-wise.
            t (np.ndarray): The current time.

        Returns:
            np.ndarray : Generated autoregressive process.

        """
        for k in range(0, self.dim):
            x[k, t] = np.dot(self.ar[k, :], x[k, (t - self.p) : t + 1])
        return x[:, t]

    def generate_ma(self, z: np.ndarray) -> np.ndarray:
        """Generate the moving average process with lagged values up until `self.q`.

        Args:
            x (np.ndarray): Array of lagged noise dimension-wise.

        Returns:
            np.ndarray : Generated moving average process.

        """
        y = np.zeros(self.dim)
        for k in range(0, self.dim):
            y[k] = np.dot(self.ma[k, :], z[k, ::-1])
        return y

    def diff_x(self, x: np.ndarray) -> np.ndarray:
        """Generate the `self.d` level differenciation of the input `x`.

        Compute for current time.

        Args:
            x (np.ndarray): Array of current values.
            t (np.ndarray): The current time.

        Returns:
            np.ndarray : Generated differenciated input values.

        """
        if np.size(x) > 0:
            y = np.zeros(self.dim)
            alpha = [(-1) ** j * comb(self.d, j) for j in range(1, self.d + 1)]
            for k in range(0, self.dim):
                y[k] = np.dot(alpha, x[k, ::-1])
            return y
        else:
            return np.array(0)

    def diff_ar(self, x: np.ndarray) -> np.ndarray:
        """Generate the `self.d` level differenciation.

        Use lagged values up until `self.p`.

        Args:
            x (np.ndarray): Array of lagged values dimension-wise.
            t (np.ndarray): The current time.

        Returns:
            np.ndarray : Generated differenciated lagged values.

        """
        if np.size(x) > 0:
            diff = np.zeros(self.dim)
            for k in range(0, self.dim):
                for i in range(1, self.p + 1):
                    for j in range(1, self.d + 1):
                        diff[k] += (
                            (-1) ** j
                            * comb(self.d, j)
                            * self.ar[k, i]
                            * x[k, np.size(x, 0) - i - j]
                        )
            return diff
        else:
            return np.array(0)

    def __str__(self) -> str:
        """ARMA info and dimension."""
        if self._name is None:
            name = super().__str__()
            info = (
                "("
                + str(self.p)
                + ","
                + str(self.d)
                + ","
                + str(self.q)
                + ",dim="
                + str(self.dim)
                + ")"
            )
            self._name = name + info
        return self._name

    def integrate(self, forecast: np.ndarray, data: np.ndarray) -> np.ndarray:
        """Undo the `d` differences of a forecast, from the end of `data`.

        Args:
            forecast (np.ndarray): Forecast of the series differenced `d` times,
                one row per timestamp.
            data (np.ndarray): Series before the forecast, one row per timestamp.

        Returns:
            np.ndarray : Forecast of the series itself.

        """
        forecast = np.asarray(forecast)
        for j in reversed(range(self.d)):
            forecast = np.diff(data, n=j, axis=0)[-1] + np.cumsum(forecast, axis=0)
        return forecast

    def params(self) -> Dict[str, Any]:
        """Constructor arguments of the ARMA model.

        `ar` is the lag polynomial, as the constructor takes it, and not the
        weights of the recursion stored in the attribute `ar`.

        Returns:
            dict[str, any] : Parameters of the ARMA model.
        """
        params = super().params()
        ar = self.ar.copy()
        ar[:, 1:] = -ar[:, 1:]
        params["ar"] = ar
        return params

    def train(self) -> "ARMA":
        """Train model using `series` as the trainning set.

        Args:
            series (np.ndarray): Input series.

        Returns:
            Model: Trained ARMA model.

        """
        # statsmodels warns about convergence and parameters: silenced here only
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.dim == 1:
                self.sm_arma = ARIMA(
                    self.get_data(tstype=np.ndarray), order=(self.p, self.d, self.q)
                ).fit()
                self.sm_arma.remove_data()
            else:
                # VARMAX has no `d`: it models the series differenced `d` times
                data = np.diff(self.get_data(tstype=np.ndarray), n=self.d, axis=0)
                self.sm_arma = sm.tsa.VARMAX(data, order=(self.p, self.q)).fit()

                # `remove_data` cause en error whenever apply is reused later
                # to get the data back. This is why this is used instead.
                removed = np.empty((1, self.dim), dtype=int)
                self.sm_arma = self.sm_arma.apply(removed)  # type: ignore
        return self

    def forecast(
        self,
        T: int,
        reset_timestamp: bool = False,
        collision: str = "overwrite",
    ) -> AnyData:
        """Forecast a timeseries.

        Knowing `series` from `start_index`, set self.data to `T`
        forecast values.

        Args:
            series (np.ndarray): Input series.
            start_index (int): Index corresponding to the series.
                starting point in a rolling forecast. E.g. With a 100 rate
                rolling window. `start_index` will increment by a 100 on
                every "roll".
            T (int): Number of forward forecast.

        Returns:
            dict[str, np.ndarray]: Possible {key :value} outputs
                - {"returns" : np.ndarray of returns}
                - {"vol" : np.ndarray of vol}.
        """
        data = self.get_data(tstype=np.ndarray)
        endog = data if self.dim == 1 else np.diff(data, n=self.d, axis=0)

        # the trained parameters, applied to the series the model holds now
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.sm_arma = self.sm_arma.apply(endog=endog)

        forecast = self.sm_arma.forecast(T)  # type: ignore
        if self.dim > 1:
            forecast = self.integrate(forecast, data)

        # numpy idiosyncratic detail :
        # (n,) array \neq (n,1) array, hence the reshape
        # data = [forecast.reshape(-1, self.dim)[:, i] for i in range(self.dim)]
        return self.set_data(
            data=forecast, reset_timestamp=reset_timestamp, collision=collision
        )
