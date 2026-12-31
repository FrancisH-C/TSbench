"""Monte Carlo replications: score forecasters over many draws of a known DGP.

``benchmark.py`` scores the forecasters on a single series, so its metrics
depend on that draw. Here the data-generating process draws ``REPLICATIONS``
independent series, every forecaster is trained and scored on each of them,
and ``Experiment.summary()`` gives the mean of each metric over the
replications, with its standard error.

Run from the repo root::

    python examples/experiments/monte_carlo.py

``seed`` makes the replications reproducible: replication ``k`` of a series
draws from a generator seeded from ``seed``, the ID of the series and ``k``.

A forecast 20 steps ahead of a stationary ARMA soon reverts to its mean, so
the means of the forecasters are close. ``Experiment.results_frame()`` holds
every replication, and comparing the forecasters replication by replication
is more precise than comparing their means.

The oracle forecasts with the true process. ``Experiment.excess_summary()``
gives the loss of each forecaster in excess of that of the oracle, the part of
its loss that a better model could remove, computed replication by
replication.
"""

from pathlib import Path

from numpy.random import PCG64, Generator

from TSbench.experiment import Experiment, ExperimentConfig, General, Output, Stage
from TSbench.metrics import mae, rmse
from TSbench.TSmodels import ARMA, Constant, Oracle

DATA_PATH = str(Path(__file__).parent / "data" / "monte_carlo")

N = 200  # length of each generated series
HOLDOUT = 20  # last HOLDOUT points are forecast and scored
TRAIN_END = N - HOLDOUT
REPLICATIONS = 50

# Data-generating process: x[t] = 0.75 x[t-1] - 0.25 x[t-2] + z[t] + 0.3 z[t-1].
dgp = ARMA(ar=[1, -0.75, 0.25], ma=[1, 0.3], name="ARMA(2,1)")

# Competing forecasters: a constant baseline, an ARMA of the right orders, a
# misspecified AR(1), and the oracle, which knows the process.
constant = Constant(rg=Generator(PCG64(2)))
arma = ARMA(p=2, q=1, rg=Generator(PCG64(3)), name="ARMA21")
ar1 = ARMA(p=1, q=0, rg=Generator(PCG64(4)), name="AR1")
oracle = Oracle(dgp, name="Oracle")
forecasters = [constant, arma, ar1, oracle]

window = {"end_index": TRAIN_END}
config = ExperimentConfig(
    general=General(data_path=DATA_PATH),
    generate=Stage(
        models=[dgp], params={"N": N}, replications=REPLICATIONS, seed=2026
    ),
    train=Stage(models=forecasters, input_loaders_params=window),
    forecast=Stage(
        models=forecasters, params={"T": HOLDOUT}, input_loaders_params=window
    ),
    output=Output(metrics=[mae, rmse]),
)


if __name__ == "__main__":
    exp = Experiment(config)
    exp.run()
    # one row per series, model and metric: n, mean, std and standard error
    print(exp.summary().round(4))

    # Every replication scores every forecaster on the same series, so that
    # comparing them replication by replication removes the variation between
    # series: the standard error of a difference is smaller than the standard
    # errors of the two means.
    frame = exp.results_frame()
    maes = frame[frame["metric"] == "mae"].pivot(
        index="replication", columns="model", values="value"
    )
    for model in ("ARMA21", "AR1"):
        difference = maes[model] - maes["Constant"]
        se = difference.std(ddof=1) / len(difference) ** 0.5
        print(f"MAE of {model} minus Constant: {difference.mean():.4f} (se {se:.4f})")

    # The loss in excess of that of the oracle, replication by replication:
    # its mean, its standard error and the mean ratio of the losses
    print(exp.excess_summary().round(4))
