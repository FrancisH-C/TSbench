from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from numpy.linalg import cholesky

from TSbench.TSdata.data import AnyData
from TSbench.TSmodels.GARCH import GARCH
from TSbench.TSmodels.models import GeneratorModel


class VEC_GARCH(GARCH):
    """Generate outputs using the diagonal VEC-GARCH model within a simulation.

    The conditional covariance follows, entry by entry,

        H[t] = C + sum_j A[j] * (e[t-j-1] e[t-j-1]^T) + sum_j B[j] * H[t-j-1]

    where `*` is the entrywise (Hadamard) product. Before the first observation,
    the returns and covariances are 0, as in `GARCH`. `H[t]` is positive
    definite when `C` is positive definite and every `A[j]` and `B[j]` is
    symmetric positive semi-definite: these conditions are checked. Use
    `VEC_SPD_GARCH` for other weights.

    For instance, `A = [a * np.ones((dim, dim))]` and
    `B = [b * np.ones((dim, dim))]` give H[t] = C + a e e^T + b H[t-1].

    Args:
        **garch_args: Arguments for `GARCH`. See `GARCH` documentation for a list
            of all supported keywords. `A` and `B` hold one `dim` by `dim`
            matrix per lag.
    """

    def __init__(self, **garch_args) -> None:
        super().__init__(**garch_args)
        self.check_weights()

    def check_dim(self) -> None:
        """Any dimension is allowed."""

    def random_weights(self) -> np.ndarray:
        """Random symmetric positive semi-definite weights, one matrix per lag.

        Each matrix is `D R D`, with `R` a random correlation matrix with
        positive entries and the diagonal of `D**2` uniform on
        `(0, 1 / (2 lag))`. The sum of the weights of `A` and `B` then stays
        below 1 for every entry, so that the covariance does not diverge.

        Returns:
            np.ndarray : Weights of shape `(lag, dim, dim)`.

        """
        weights = np.empty((self.lag, self.dim, self.dim))
        for j in range(self.lag):
            G = self.rg.uniform(size=(self.dim, self.dim))
            R = G @ G.T
            sd = np.sqrt(np.diag(R))
            R /= np.outer(sd, sd)
            D = np.sqrt(self.rg.uniform(size=self.dim) / (2 * self.lag))
            weights[j] = np.outer(D, D) * R
        return weights

    def check_weights(self) -> None:
        """Check that the covariance stays positive definite.

        Raises:
            ValueError: If `C` is not symmetric positive definite, or if a
                matrix of `A` or `B` is not symmetric positive semi-definite.

        """
        hint = " Use VEC_SPD_GARCH for other weights."
        C = np.asarray(self.C, dtype=float)
        if C.shape != (self.dim, self.dim) or not np.allclose(C, C.T):
            raise ValueError(f"`C` must be a symmetric {self.dim}x{self.dim} matrix.")
        if np.linalg.eigvalsh(C)[0] <= 0:
            raise ValueError("`C` must be positive definite." + hint)
        for name, weights in (("A", self.A), ("B", self.B)):
            weights = np.asarray(weights, dtype=float)
            if self.dim == 1:
                weights = weights.reshape(-1, 1, 1)
            if weights.shape[1:] != (self.dim, self.dim):
                raise ValueError(
                    f"`{name}` must hold one {self.dim}x{self.dim} matrix per lag."
                )
            for W in weights:
                if not np.allclose(W, W.T):
                    raise ValueError(f"`{name}` must be symmetric." + hint)
                eigenvalues = np.linalg.eigvalsh(W)
                if eigenvalues[0] < -1e-10 * max(1.0, np.abs(eigenvalues).max()):
                    raise ValueError(
                        f"`{name}` must be positive semi-definite." + hint
                    )

    def generate(
        self, N: int, reset_timestamp: bool = True, collision: str = "overwrite"
    ) -> AnyData:
        """Generate `N` values using VEC-GARCH.

        Args:
            N (int): Number of observations to generate.
            reset_timestamp (bool): Whether the timestamps start at 0 (default)
                or after the last timestamp of the model's data.
            collision (str): What to do with the model's data, as in
                `TSloader.add_data`. The default, 'overwrite', replaces it.

        Returns:
            AnyData: The data of the model, which holds the generated series.
        """
        # initialization
        epsilon = np.zeros((N, self.dim))
        H = np.zeros((N, self.dim, self.dim))  # conditional covariance
        vol = np.zeros((N, self.dim, self.dim))  # its Cholesky factor
        z = self.rg.standard_normal(size=(N, self.dim))

        # generate observations
        for t in range(N):
            H[t] = self.C + self.generate_ma(epsilon, t) + self.generate_ar(H, t)
            vol[t] = cholesky(H[t])
            epsilon[t] = np.dot(vol[t], z[t])

        return self.set_data(
            data=[self.drift + epsilon, vol],
            reset_timestamp=reset_timestamp,
            collision=collision,
        )

    def conditional_forecast(self, history: np.ndarray, T: int) -> np.ndarray:
        """Optimal forecast of the next `T` observations, knowing the process.

        The forecast of the returns is their mean, `drift`, and that of the
        volatility features the Cholesky factor of the conditional covariance
        expected at each horizon. It is exact: the history holds the Cholesky
        factors of the conditional covariances.

        Args:
            history (np.ndarray): The returns and the Cholesky factors of their
                conditional covariances, of shape `(n, dim, 1 + dim)`.
            T (int): Number of observations to forecast.

        Returns:
            np.ndarray: Of shape `(T, dim, 1 + dim)`.

        Raises:
            ValueError: If a covariance that the forecast needs is missing.

        """
        history = np.asarray(history, dtype=float)
        n = len(history)
        if np.isnan(history[max(n - self.lag, 0) :]).any():
            raise ValueError(
                f"The oracle of {self} needs the last returns and the Cholesky "
                "factors of their conditional covariances"
            )
        A = np.reshape(self.A, (self.q, self.dim, self.dim))
        B = np.reshape(self.B, (self.p, self.dim, self.dim))
        epsilon = history[:, :, 0] - self.drift
        L = history[:, :, 1:]
        # the outer products of the errors to come are expected to be the
        # covariances
        outer = np.concatenate(
            [
                np.einsum("ti,tj->tij", epsilon, epsilon),
                np.zeros((T, self.dim, self.dim)),
            ]
        )
        H = np.concatenate(
            [np.einsum("tij,tkj->tik", L, L), np.zeros((T, self.dim, self.dim))]
        )
        forecast = np.empty((T, self.dim, 1 + self.dim))
        forecast[:, :, 0] = self.drift
        for t in range(n, n + T):
            H[t] = (
                self.C
                + sum(A[j] * outer[t - j - 1] for j in range(min(self.q, t)))
                + sum(B[j] * H[t - j - 1] for j in range(min(self.p, t)))
            )
            outer[t] = H[t]
            forecast[t - n, :, 1:] = cholesky(H[t])
        return forecast

    def generate_ar(self, H: np.ndarray, t: int) -> np.ndarray:
        """Generate the VEC-GARCH autoregressive process.

        Use up until `self.p`.

        Args:
            H (np.ndarray): Array of lagged covariance matrices.
            t (np.ndarray): The current time.

        Returns:
            np.ndarray : Generated autoregressive process.

        """
        y = np.zeros((self.dim, self.dim))
        for j in range(0, min(self.p, t)):
            y += self.B[j] * H[t - j - 1]
        return y

    def generate_ma(self, epsilon: np.ndarray, t: int) -> np.ndarray:
        """Generate the VEC-GARCH moving average process.

        Use up until `self.q`.

        Args:
            epsilon (np.ndarray): Array of lagged returns dimension-wise.
            t (np.ndarray): The current time.

        Returns:
            np.ndarray : Generated moving average process.

        """
        y = np.zeros((self.dim, self.dim))
        for j in range(0, min(self.q, t)):
            y += self.A[j] * np.outer(epsilon[t - j - 1], epsilon[t - j - 1])
        return y


class VEC_SPD_GARCH(VEC_GARCH):
    """Generate outputs using the SPD-VEC-GARCH models within a simulation.

    Follows the `VEC_GARCH` recursion with any weights: when the symmetric part
    of the recursion is not positive definite, its diagonal is translated by the
    smallest amount that makes it so.

    Args:
        **garch_args: Arguments for `GARCH`. See `GARCH` documentation for a list
            of all supported keywords.

    """

    def __init__(self, **garch_args) -> None:
        super().__init__(**garch_args)

    def check_weights(self) -> None:
        """Accept any weights: `generate` makes the covariance positive definite."""

    def conditional_forecast(self, history: np.ndarray, T: int) -> np.ndarray:
        """Not available: the recursion cannot be recovered from the series.

        When `generate` translates the diagonal, the covariance it records is no
        longer the recursion that the next covariance follows.

        Raises:
            NotImplementedError: Always.

        """
        raise NotImplementedError(
            "VEC_SPD_GARCH has no oracle forecast: its recursion cannot be "
            "recovered from the covariances when the diagonal was translated"
        )

    def generate(
        self,
        N: int,
        reset_timestamp: bool = True,
        collision: str = "overwrite",
        verbose: bool = False,
    ) -> AnyData:
        """Generate `N` values using VEC-SPD-GARCH.

        Args:
            N (int): Number of observations to generate.
            reset_timestamp (bool): Whether the timestamps start at 0 (default)
                or after the last timestamp of the model's data.
            collision (str): What to do with the model's data, as in
                `TSloader.add_data`. The default, 'overwrite', replaces it.
            verbose (bool): Whether to print how many times the diagonal was
                translated. Default is False.

        Returns:
            AnyData: The data of the model, which holds the generated series.
        """
        # initialization
        epsilon = np.zeros((N, self.dim))
        J = np.zeros((N, self.dim, self.dim))  # VEC-GARCH recursion
        vol = np.zeros((N, self.dim, self.dim))  # Cholesky factor of the covariance
        z = self.rg.standard_normal(size=(N, self.dim))

        # generate observations
        translations = 0
        for t in range(N):
            J[t] = self.C + self.generate_ma(epsilon, t) + self.generate_ar(J, t)

            # Symmetrize
            H = (J[t] + np.transpose(J[t])) / 2

            # Smallest translation of the diagonal that makes it positive definite,
            # with a margin for machine error
            eigenvalues = np.linalg.eigvalsh(H)
            margin = 1e-6 * np.abs(eigenvalues).max()
            if eigenvalues[0] < margin:
                H += (margin - eigenvalues[0]) * np.eye(self.dim)
                translations += 1

            vol[t] = cholesky(H)
            epsilon[t] = np.matmul(vol[t], z[t])
        if translations > 0 and verbose:
            print(
                "Number of translations to make matrix positive definite :",
                translations,
            )

        return self.set_data(
            data=[self.drift + epsilon, vol],
            reset_timestamp=reset_timestamp,
            collision=collision,
        )

    def __repr__(self) -> str:
        """VGARCH info and dimension."""
        name = super().__str__()
        info = "(" + str(self.p) + ", " + str(self.q) + ", dim=" + str(self.dim) + ")"
        return name + info


class DCC_GARCH(GeneratorModel):
    """Generate outputs using the DCC-GARCH models within a simulation.

    Args:
        update_rule (Callable[...,int], optional): How to update the correlation matrix
            at each timestep. Default is `self.DCCE`.
        univariate (list[GARCH], optional): List of `self.dim` GARCH-type model used to
            generate the univariate variance. Default is to have a list of
            `self.dim` `GARCH` model.
        R (np.ndarray, optional): A correlation matrix. Default is the identity matrix.
        theta1 (float): Weight of the correlation of the latest standardized
            returns in the update of the correlation matrix. Default is 0.05.
        theta2 (float): Weight of the previous correlation matrix in that
            update. Default is 0.05.
        **model_args: Arguments for `Model`. Possible keywords are `dim`, `lag`
            and `corr`.
    """

    def __init__(
        self,
        update_rule: Optional[Callable[..., int]] = None,
        univariate: Optional[list[GARCH]] = None,
        R: Optional[np.ndarray] = None,
        theta1: float = 0.05,
        theta2: float = 0.05,
        **model_args,
    ) -> None:
        super().__init__(**model_args)

        if univariate is None:
            self.univariate = [
                GARCH(lag=self.lag, rg=self.rg) for _ in range(0, self.dim)
            ]
        else:
            self.univariate = univariate

        if R is None:
            self.R = self.corr_mat.mat
        else:
            self.R = R

        self.theta1 = theta1
        self.theta2 = theta2
        if update_rule is None:
            # lambda function can't be pickle so theta can't be pass as parameter
            self.update_rule = self.DCCE
        else:
            self.update_rule = update_rule

    def generate(
        self, N: int, reset_timestamp: bool = True, collision: str = "overwrite"
    ) -> AnyData:
        """Generate `N` values using DCC-GARCH.

        Args:
            N (int): Number of observations to generate.
            reset_timestamp (bool): Whether the timestamps start at 0 (default)
                or after the last timestamp of the model's data.
            collision (str): What to do with the model's data, as in
                `TSloader.add_data`. The default, 'overwrite', replaces it.

        Returns:
            AnyData: The data of the model, which holds the generated series.
        """
        # initialization
        epsilon = np.zeros((N, self.dim))
        h = np.zeros((N, self.dim))  # conditional variances
        u = np.zeros((self.dim, N))  # standardized returns
        vol = np.zeros((N, self.dim, self.dim))  # Cholesky factor of the covariance
        z = self.rg.standard_normal(size=(self.dim, N))

        R0 = self.R
        for t in range(0, N):
            for i, garch in enumerate(self.univariate):
                h[t, i] = garch.conditional_variance(epsilon[:, [i]], h[:, [i]], t)
            if t >= 2:
                self.update_rule(
                    z=u, R0=R0, t=t, theta1=self.theta1, theta2=self.theta2
                )

            D = np.diag(np.sqrt(h[t]))
            vol[t] = cholesky(D @ self.R @ D)
            epsilon[t] = vol[t] @ z[:, t]
            u[:, t] = epsilon[t] / np.sqrt(h[t])
        self.R = R0  # the next series starts from the same matrix

        return self.set_data(
            data=[epsilon, vol], reset_timestamp=reset_timestamp, collision=collision
        )

    set_feature_label = GARCH.set_feature_label

    def conditional_forecast(self, history: np.ndarray, T: int) -> np.ndarray:
        """Optimal forecast of the next observation, knowing the process.

        The forecast of the returns is 0, their mean, and that of the volatility
        features the Cholesky factor of the next conditional covariance. It is
        exact: the history holds the Cholesky factors of the conditional
        covariances, from which the variances, the standardized returns and the
        correlation follow.

        Args:
            history (np.ndarray): The returns and the Cholesky factors of their
                conditional covariances, of shape `(n, dim, 1 + dim)`.
            T (int): Number of observations to forecast: 1 only, since the
                correlation of the next steps has no closed form.

        Returns:
            np.ndarray: Of shape `(1, dim, 1 + dim)`.

        Raises:
            ValueError: If `T` is not 1, if the history has fewer than 2
                observations, or if the last ones are missing.

        """
        if T != 1:
            raise ValueError(
                f"The oracle of {self} forecasts one step only: use T=1, such as "
                "in a rolling window with test_size=1"
            )
        history = np.asarray(history, dtype=float)
        n = len(history)
        lag = max(max(garch.lag for garch in self.univariate), 2)
        if n < 2 or np.isnan(history[max(n - lag, 0) :]).any():
            raise ValueError(
                f"The oracle of {self} needs the last {lag} returns and the "
                "Cholesky factors of their conditional covariances"
            )
        epsilon = history[:, :, 0]
        L = history[:, :, 1:]
        H = np.einsum("tij,tkj->tik", L, L)
        h = np.diagonal(H, axis1=1, axis2=2)
        sd = np.sqrt(h[-1])

        # the next variances, by the univariate GARCH
        h_next = np.array(
            [
                garch.variance_forecast(epsilon[:, i], h[:, i], 1)[0]
                for i, garch in enumerate(self.univariate)
            ]
        )
        # the next correlation, by the update rule, from the last one
        R0 = self.R
        u = np.zeros((self.dim, n + 1))
        u[:, :n] = (epsilon / np.sqrt(h)).T
        self.R = H[-1] / np.outer(sd, sd)
        try:
            self.update_rule(z=u, R0=R0, t=n, theta1=self.theta1, theta2=self.theta2)
            R = self.R
        finally:
            self.R = R0

        D = np.diag(np.sqrt(h_next))
        forecast = np.zeros((1, self.dim, 1 + self.dim))
        forecast[0, :, 1:] = cholesky(D @ R @ D)
        return forecast

    def __repr__(self) -> str:
        """GARCH info by dimension."""
        name = super().__repr__()
        output = " with"
        for garch in self.univariate:
            output = output + ", " + str(garch)

        return name + output

    def DCCE(
        self,
        z: np.ndarray,
        R0: np.ndarray,
        t: int,
        theta1: float = 0.05,
        theta2: float = 0.05,
    ) -> None:
        """Update the correlation matrix as Tse and Tsui (2002) do.

        R[t] = (1 - theta1 - theta2) R0 + theta1 Psi[t-1] + theta2 R[t-1], where
        Psi[t-1] is the correlation of the last two standardized returns. It
        is not the DCC of Engle (2002), which normalizes a covariance instead.

        Args:
            z (np.ndarray): Returns divided by their conditional standard
                deviation, one row per dimension.
            R0 (np.ndarray): Initial correlation matrix.
            t (int): The current time.
            theta1 (float): Weight of the correlation of the latest
                standardized returns. Default is 0.05.
            theta2 (float): Weight of the previous correlation matrix. Default
                is 0.05.

        """
        m = 2
        u = z[:, t - m : t]
        psi = np.eye(self.dim)
        for i in range(0, self.dim):
            for j in range(0, self.dim):
                psi[i, j] = np.matmul(u[i, :], u[j, :]) / np.sqrt(
                    np.linalg.norm(u[i, :]) ** 2 * np.linalg.norm(u[j, :]) ** 2
                )
        self.R = np.dot(1 - theta1 - theta2, R0) + theta1 * psi + np.dot(theta2, self.R)
