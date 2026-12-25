from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from numpy.linalg import cholesky

from TSbench.TSdata.data import AnyData
from TSbench.TSmodels.GARCH import GARCH
from TSbench.TSmodels.models import GeneratorModel


class VEC_GARCH(GARCH):
    """Generate outputs using the VEC-GARCH models within a simulation.

    Args:
        **garch_args: Arguments for `GARCH`. See `GARCH` documentation for a list
            of all supported keywords.
    """

    def __init__(self, **garch_args) -> None:
        """Initialize VEC_GARCH."""
        super().__init__(**garch_args)

    def generate(
        self, N: int, reset_timestamp: bool = True, collision: str = "overwrite"
    ) -> AnyData:
        """Generate `N` values using VEC-GARCH.

        Args:
            N (int): Number of observations to generate.

        Returns:
            dict[str, np.ndarray] : {key :value} outputs
                - {"returns"  : np.ndarray of returns}
                - {"vol"  : np.ndarray of vol}.
        """
        # initialization
        epsilon = np.zeros((N, self.dim))
        H = np.zeros((N, self.dim, self.dim))  # conditional covariance
        vol = np.zeros((N, self.dim, self.dim))  # its Cholesky factor
        H[: self.lag] = vol[: self.lag] = np.eye(self.dim)
        z = self.rg.standard_normal(size=(N, self.dim))

        # generate observations
        for t in range(self.lag, N):
            H[t] = self.C + self.generate_ma(epsilon, t) + self.generate_ar(H, t)
            vol[t] = cholesky(H[t])
            epsilon[t] = np.dot(vol[t], z[t])

        return self.set_data(
            data=[self.drift + epsilon, vol],
            reset_timestamp=reset_timestamp,
            collision=collision,
        )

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
        for j in range(0, self.p):
            y += np.matmul(self.B[j, :, :], H[t - j - 1, :, :])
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
        for j in range(0, self.q):
            y += np.matmul(
                self.A[j, :, :], np.outer(epsilon[t - j - 1, :], epsilon[t - j - 1, :])
            )
        return y


class VEC_SPD_GARCH(VEC_GARCH):
    """Generate outputs using the SPD-VEC-GARCH models within a simulation.

    Args:
        **garch_args: Arguments for `GARCH`. See `GARCH` documentation for a list
            of all supported keywords.

    """

    def __init__(self, **garch_args) -> None:
        """Initialize VEC_SPC_GARCH."""
        super().__init__(**garch_args)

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

        Returns:
            dict[str, np.ndarray] : {key :value} outputs :
                - {"returns"  : np.ndarray of returns}
                - {"vol"  : np.ndarray of vol}
        """
        # initialization
        epsilon = np.zeros((N, self.dim))
        J = np.zeros((N, self.dim, self.dim))  # VEC-GARCH recursion
        vol = np.zeros((N, self.dim, self.dim))  # Cholesky factor of the covariance
        J[: self.lag] = vol[: self.lag] = np.eye(self.dim)
        z = self.rg.standard_normal(size=(N, self.dim))

        # generate observations
        translations = 0
        for t in range(self.lag, N):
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
        for j in range(0, self.p):
            y += np.matmul(self.B[j, :, :], H[t - j - 1, :, :])
        return y

    def generate_ma(self, epsilon: np.ndarray, t: int) -> np.ndarray:
        """Generate the VEC-SPD-GARCH moving average process.

        Use up until `self.q`.

        Args:
            epsilon (np.ndarray): Array of lagged returns dimension-wise.
            t (np.ndarray): The current time.

        Returns:
            np.ndarray : Generated moving average process.

        """
        y = np.zeros((self.dim, self.dim))
        for j in range(0, self.q):
            y += np.dot(
                self.A[j, :, :], np.outer(epsilon[t - j - 1, :], epsilon[t - j - 1, :])
            )
        return y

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
        """Initialize DCC_GARCH."""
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

        Returns:
            dict[str, np.ndarray]: {key :value} outputs
                - {"returns"  : np.ndarray of returns}
                - {"vol"  : np.ndarray of vol}.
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
        """Update correlation matrix using DCC_E (Engle 2000).

        Args:
            z (np.ndarray): Returns divided by their conditional standard
                deviation, one row per dimension.
            R0 (np.ndarray): Initial correlation matrix.
            t (np.ndarray): The current time.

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
