"""The data-generating process and the forecasters of the case study.

They show how to extend TSbench: a generator built on DCC_GARCH, with the
optimal forecast that `Oracle` needs, and forecasters built on
ForecastingModel and ArchModel.
"""

from typing import Optional

import numpy as np

from TSbench.metrics import qlike
from TSbench.TSmodels import DCC_GARCH, GARCH, ArchModel
from TSbench.TSmodels.models import ForecastingModel, GeneratorModel

FEATURES = ["returns", "vol", "r1", "r2", "corr", "vol1", "vol2"]


class DCCPortfolio(GeneratorModel):
    """A portfolio of the two assets of a DCC-GARCH.

    The assets follow the DCC_GARCH of TSbench: each variance follows its
    GARCH(1, 1), and the correlation follows Tse and Tsui (2002). The series
    holds seven features:

    - "returns", the returns of the portfolio, w' e[t];
    - "vol", their conditional standard deviation, sqrt(w' H[t] w), which only
      a simulation gives;
    - "r1" and "r2", the returns of the two assets;
    - "corr", their conditional correlation;
    - "vol1" and "vol2", their conditional standard deviations.

    With the last three, the conditional covariance of the assets is known,
    so that `conditional_forecast` gives the optimal forecast, for `Oracle`.

    Args:
        margins (list[tuple[float, float, float]]): (C, A, B) of the GARCH(1, 1)
            of each asset.
        R (np.ndarray): The correlation matrix R0.
        theta1 (float): Weight of the correlation of the last two standardized
            returns.
        theta2 (float): Weight of the previous correlation.
        weights (tuple[float, float]): Weights of the portfolio.
        burn (int): Number of observations generated, then discarded, so that
            the series does not depend on its start. Default is 500.
        **model_args: Arguments for `GeneratorModel`, such as ``rg`` and
            ``name``.

    """

    def __init__(
        self,
        margins,
        R,
        theta1: float,
        theta2: float,
        weights=(0.5, 0.5),
        burn: int = 500,
        **model_args,
    ) -> None:
        super().__init__(**model_args)
        self.margins = margins
        self.R = np.asarray(R, dtype=float)
        self.theta1 = theta1
        self.theta2 = theta2
        self.weights = np.asarray(weights, dtype=float)
        self.burn = burn

    def set_feature_label(self, feature_label: Optional[list[str]] = None) -> None:
        if feature_label is None:
            feature_label = FEATURES
        self.feature_label = np.array(feature_label)

    def generate(
        self, N: int, reset_timestamp: bool = True, collision: str = "overwrite"
    ):
        """Generate `N` observations, after `burn` discarded ones.

        Args:
            N (int): Number of observations to generate.
            reset_timestamp (bool): Whether the timestamps start at 0 (default).
            collision (str): As in `TSloader.add_data`.

        Returns:
            The data of the model: the five features.

        """
        dcc = self._dcc(rg=self.rg)
        total = N + self.burn
        dcc.generate(total)
        data = np.asarray(dcc.get_data(tstype=np.ndarray)).reshape(total, 2, -1)
        data = data[self.burn:]
        returns, factors = data[:, :, 0], data[:, :, 1:]
        portfolio = returns @ self.weights
        # H = L L', with L the Cholesky factor of H
        H = factors @ np.transpose(factors, (0, 2, 1))
        vol = np.sqrt(np.einsum("i,tij,j->t", self.weights, H, self.weights))
        corr = H[:, 0, 1] / np.sqrt(H[:, 0, 0] * H[:, 1, 1])
        sd = np.sqrt(np.diagonal(H, axis1=1, axis2=2))
        return self.set_data(
            data=[
                portfolio.reshape(N, 1),
                vol.reshape(N, 1),
                returns[:, [0]],
                returns[:, [1]],
                corr.reshape(N, 1),
                sd[:, [0]],
                sd[:, [1]],
            ],
            reset_timestamp=reset_timestamp,
            collision=collision,
        )

    def _dcc(self, rg=None) -> DCC_GARCH:
        """The DCC_GARCH of the assets."""
        return DCC_GARCH(
            dim=2,
            univariate=[GARCH(A=[a], B=[b], C=c) for c, a, b in self.margins],
            R=self.R,
            theta1=self.theta1,
            theta2=self.theta2,
            rg=rg,
        )

    def conditional_forecast(self, history: np.ndarray, T: int) -> np.ndarray:
        """Optimal forecast of the next day, knowing the process.

        The returns of the assets and their conditional covariances, from
        "vol1", "vol2" and "corr", make the history of the DCC_GARCH, whose
        `conditional_forecast` gives the next covariance. The forecasts of the
        returns are 0, their mean, and those of "vol", "corr", "vol1" and
        "vol2" their next values: exact, one day ahead.

        Args:
            history (np.ndarray): The observations, of shape `(n, 1, 7)`, with
                the features of `feature_label`.
            T (int): Number of days to forecast: 1 only, as for DCC_GARCH.

        Returns:
            np.ndarray: The forecast, of shape `(1, 1, 7)`.

        """
        history = np.asarray(history, dtype=float)[:, 0, :]
        column = {feature: k for k, feature in enumerate(self.feature_label)}
        returns = history[:, [column["r1"], column["r2"]]]
        sd = history[:, [column["vol1"], column["vol2"]]]
        rho = history[:, column["corr"]]
        # the Cholesky factors of the covariances D R D, as DCC_GARCH has them
        L = np.zeros((len(history), 2, 2))
        L[:, 0, 0] = sd[:, 0]
        L[:, 1, 0] = rho * sd[:, 1]
        L[:, 1, 1] = np.sqrt(1 - rho**2) * sd[:, 1]
        dcc_history = np.concatenate([returns[:, :, None], L], axis=2)
        forecast = self._dcc().conditional_forecast(dcc_history, T)[0]
        mean, L = forecast[:, 0], forecast[:, 1:]
        H = L @ L.T
        values = {
            "returns": self.weights @ mean,
            "vol": np.sqrt(self.weights @ H @ self.weights),
            "r1": mean[0],
            "r2": mean[1],
            "corr": H[0, 1] / np.sqrt(H[0, 0] * H[1, 1]),
            "vol1": np.sqrt(H[0, 0]),
            "vol2": np.sqrt(H[1, 1]),
        }
        return np.array([[[values[feature] for feature in self.feature_label]]])


class Historical(ForecastingModel):
    """The mean and the standard deviation of the training returns."""

    def set_feature_label(self, feature_label: Optional[list[str]] = None) -> None:
        if feature_label is None:
            feature_label = ["returns", "vol"]
        self.feature_label = np.array(feature_label)

    def train(self) -> "Historical":
        """Estimate the mean and the standard deviation of the returns.

        Returns:
            Historical: The trained model.

        """
        returns = self.get_data()["returns"].to_numpy(dtype=float)
        self.mean, self.std = returns.mean(), returns.std(ddof=1)
        return self

    def forecast(
        self, T: int, reset_timestamp: bool = False, collision: str = "overwrite"
    ):
        """Forecast the mean and the standard deviation, `T` times.

        Args:
            T (int): Number of observations to forecast.
            reset_timestamp (bool): Whether the timestamps start at 0.
            collision (str): As in `TSloader.add_data`.

        Returns:
            The data of the model: the forecasts.

        """
        return self.set_data(
            data=[np.full((T, 1), self.mean), np.full((T, 1), self.std)],
            reset_timestamp=reset_timestamp,
            collision=collision,
        )


class RobustArchModel(ArchModel):
    """An ArchModel that keeps its parameters when arch fails to estimate them.

    Over thousands of estimations, the optimizer of arch sometimes stops
    without converging. The model then keeps the parameters of its last
    estimation, as is usual in rolling studies, and counts the failure in
    `failures`. Its first estimation must succeed.

    Args:
        **model_args: Arguments for `ArchModel`, such as ``name``.

    """

    def __init__(self, **model_args) -> None:
        super().__init__(**model_args)
        self.failures = 0

    def train(self) -> "RobustArchModel":
        """Estimate the parameters, or keep those of the last estimation.

        Returns:
            RobustArchModel: The trained model.

        Raises:
            RuntimeError: If the first estimation fails.

        """
        if not hasattr(self, "coef"):
            return super().train()
        try:
            return super().train()
        except RuntimeError:
            self.failures += 1
            return self


class RiskMetrics(ArchModel):
    """The exponential smoothing of RiskMetrics (1996), with lambda = 0.94.

    sigma2[t] = 0.06 r[t-1]**2 + 0.94 sigma2[t-1], with a zero mean: an
    ArchModel with fixed parameters, which training leaves as they are.
    """

    def __init__(self, **model_args) -> None:
        super().__init__(
            mean="zero",
            coef={"omega": 0.0, "alpha[1]": 0.06, "beta[1]": 0.94},
            **model_args,
        )

    def train(self) -> "RiskMetrics":
        """Keep the parameters of RiskMetrics.

        Returns:
            RiskMetrics: The model.

        """
        return self


class CCC(ForecastingModel):
    """The constant conditional correlation model of Bollerslev (1990).

    Each asset gets a GARCH(1, 1) of arch, a `RobustArchModel`, and their
    correlation is that of their standardized residuals, which stays
    constant. The forecast of the variance of the portfolio is w' D R D w,
    with D the forecast standard deviations of the assets. It forecasts the
    seven features of `DCCPortfolio`, the correlation and the standard
    deviations of the assets included.

    Args:
        weights (tuple[float, float]): Weights of the portfolio.
        **model_args: Arguments for `ForecastingModel`, such as ``name``.

    """

    def __init__(self, weights=(0.5, 0.5), **model_args) -> None:
        super().__init__(**model_args)
        self.weights = np.asarray(weights, dtype=float)
        self.assets = [
            RobustArchModel(name=f"{self}-{asset}") for asset in ("r1", "r2")
        ]

    @property
    def failures(self) -> int:
        """The number of failed estimations of the GARCH of the assets."""
        return sum(asset.failures for asset in self.assets)

    def set_feature_label(self, feature_label: Optional[list[str]] = None) -> None:
        if feature_label is None:
            feature_label = FEATURES
        self.feature_label = np.array(feature_label)

    def _asset_returns(self) -> list[np.ndarray]:
        data = self.get_data()
        return [data[feature].to_numpy(dtype=float) for feature in ("r1", "r2")]

    def train(self) -> "CCC":
        """Estimate the GARCH of each asset, then their correlation.

        Returns:
            CCC: The trained model.

        """
        residuals = []
        for asset, returns in zip(self.assets, self._asset_returns(), strict=True):
            _set_returns(asset, returns)
            asset.train()
            params = np.array(list(asset.coef.values()))
            fixed = asset.arch_model(returns).fix(params)
            residuals.append(fixed.std_resid)
        self.correlation = float(np.corrcoef(residuals)[0, 1])
        return self

    def forecast(
        self, T: int, reset_timestamp: bool = False, collision: str = "overwrite"
    ):
        """Forecast the portfolio and the assets `T` steps ahead.

        Args:
            T (int): Number of observations to forecast.
            reset_timestamp (bool): Whether the timestamps start at 0.
            collision (str): As in `TSloader.add_data`.

        Returns:
            The data of the model: the forecasts of the seven features.

        """
        means, stds = [], []
        for asset, returns in zip(self.assets, self._asset_returns(), strict=True):
            _set_returns(asset, returns)
            forecast = asset.forecast(T)
            means.append(forecast["returns"].to_numpy())
            stds.append(forecast["vol"].to_numpy())
        w1, w2 = self.weights
        mean = w1 * means[0] + w2 * means[1]
        variance = (
            (w1 * stds[0]) ** 2
            + (w2 * stds[1]) ** 2
            + 2 * w1 * w2 * self.correlation * stds[0] * stds[1]
        )
        return self.set_data(
            data=[
                mean.reshape(T, 1),
                np.sqrt(variance).reshape(T, 1),
                means[0].reshape(T, 1),
                means[1].reshape(T, 1),
                np.full((T, 1), self.correlation),
                stds[0].reshape(T, 1),
                stds[1].reshape(T, 1),
            ],
            reset_timestamp=reset_timestamp,
            collision=collision,
        )


def _set_returns(model: ArchModel, returns: np.ndarray) -> None:
    """Give returns to an ArchModel, whose other feature, "vol", is unknown."""
    n = len(returns)
    model.set_data(data=[returns.reshape(n, 1), np.full((n, 1), np.nan)])


def qlike_proxy(y_true, y_pred, std):
    """QLIKE of the forecast variance against the squared return.

    With real data, the variance is unknown: the squared return, whose
    conditional mean is the variance when the mean is zero, as here, stands in
    for it. QLIKE ranks forecasts as the true variance would, on average
    (Patton, 2011), with much more noise. The forecast of the mean, `y_pred`,
    does not enter.

    Args:
        y_true (np.ndarray): The returns.
        y_pred (np.ndarray): The forecasts of the returns, not used.
        std (np.ndarray): The forecasts of their standard deviation.

    Returns:
        float: The QLIKE loss.

    """
    del y_pred
    return qlike(np.asarray(y_true) ** 2, np.asarray(std) ** 2)
