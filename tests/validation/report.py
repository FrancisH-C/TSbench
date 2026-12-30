"""Table of the moments of the validation, for docs/source/validation.rst.

It estimates the moments on the paths of the validation tests, with the same
seeds, and prints them as a reStructuredText table. It needs arch. Run from
the repo root::

    python -m tests.validation.report
"""

import numpy as np

from tests.validation import test_arma, test_garch, test_multivariate_garch
from tests.validation.theory import (
    acf_squares,
    arma_autocovariances,
    autocovariances,
    estimate,
    garch11_moments,
    kurtosis,
)


def _rows():
    """(process, moment, theory, statistic, path) of every row."""
    ar, ma = [1, -0.75, 0.25], [1, 0.3]
    path, _, _ = test_arma._path_and_innovations(ar, ma, 1.0, 200_000, seed=2)
    gamma = arma_autocovariances(ar, ma, 1.0, 2)
    for k in range(3):
        yield (
            "ARMA(2,1)",
            f"autocovariance at lag {k}",
            gamma[k],
            lambda x, k=k: autocovariances(x, k)[k],
            path[1000:, 0],
        )
    path, _, _ = test_arma._path_and_innovations(
        ar, ma, 1.0, 100_000, seed=3, drift=0.4
    )
    yield "ARMA(2,1), drift 0.4", "mean", 0.4 / np.sum(ar), np.mean, path[1000:, 0]

    for C, a, b in [(0.2, 0.1, 0.8), (1.0, 0.05, 0.9)]:
        process = f"GARCH(1,1), {C}, {a}, {b}"
        returns = test_garch._long_returns(C, a, b)
        theory = garch11_moments(C, a, b, 2)
        yield process, "variance", theory["variance"], np.var, returns
        yield process, "kurtosis", theory["kurtosis"], kurtosis, returns
        for k in range(2):
            yield (
                process,
                f"autocorrelation of the squares at lag {k + 1}",
                theory["acf_squares"][k],
                lambda x, k=k: acf_squares(x, 2)[k],
                returns,
            )

    vec = test_multivariate_garch
    returns = vec._long_vec_garch()
    expected = vec.C / (1 - vec.A - vec.B)
    for i, j in [(0, 0), (0, 1), (1, 1)]:
        yield (
            "VEC-GARCH(1,1), dim 2",
            f"covariance ({i + 1}, {j + 1})",
            expected[i, j],
            lambda x, i=i, j=j: np.mean(x[:, i] * x[:, j]),
            returns,
        )
    for i in range(2):
        moments = garch11_moments(vec.C[i, i], vec.A[i, i], vec.B[i, i], 1)
        yield (
            "VEC-GARCH(1,1), dim 2",
            f"kurtosis of margin {i + 1}",
            moments["kurtosis"],
            lambda x, i=i: kurtosis(x[:, i]),
            returns,
        )

    returns, H = vec._long_dcc()
    for i, (c, a, b) in enumerate(vec.MARGINS):
        moments = garch11_moments(c, a, b, 1)
        yield (
            "DCC-GARCH, dim 2",
            f"variance of margin {i + 1}",
            moments["variance"],
            np.var,
            returns[:, i],
        )
        yield (
            "DCC-GARCH, dim 2",
            f"kurtosis of margin {i + 1}",
            moments["kurtosis"],
            kurtosis,
            returns[:, i],
        )
    u = returns / np.sqrt(np.diagonal(H, axis1=1, axis2=2))
    correlations = H[:, 0, 1] / np.sqrt(H[:, 0, 0] * H[:, 1, 1])
    yield (
        "DCC-GARCH, dim 2",
        "mean of u1 u2 minus the conditional correlation",
        0.0,
        np.mean,
        u[:, 0] * u[:, 1] - correlations,
    )


def main():
    print(".. list-table::")
    print("   :header-rows: 1")
    print()
    header = ["Process", "Moment", "Theory", "Estimate", "Standard error", "Distance"]
    print("   * - " + "\n     - ".join(header))
    for process, moment, theory, statistic, path in _rows():
        value, se = estimate(statistic, path)
        distance = (float(value) - theory) / float(se)
        cells = [
            process,
            moment,
            f"{theory:.4f}",
            f"{float(value):.4f}",
            f"{float(se):.4f}",
            f"{distance:+.1f}",
        ]
        print("   * - " + "\n     - ".join(cells))


if __name__ == "__main__":
    main()
