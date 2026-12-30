"""Compare forecasters: Diebold-Mariano tests and the model confidence set.

A rolling window on the timestamp axis refits every forecaster on the series up
to each timestamp, from the 100th on, and forecasts the next one, so that every
forecast is one step ahead. Then:

- ``Experiment.diebold_mariano()`` tests, for every pair of forecasters, the
  null hypothesis that the two are equally accurate;
- ``Experiment.model_confidence_set()`` gives the set of forecasters that holds
  the best of them with probability at least 90%.

Run from the repo root::

    python examples/experiments/comparison.py
"""

from pathlib import Path

from numpy.random import PCG64, Generator

from TSbench.experiment import (
    Experiment,
    ExperimentConfig,
    General,
    Output,
    RollingWindow,
    Stage,
)
from TSbench.metrics import mae, rmse
from TSbench.TSmodels import ARMA, Constant

DATA_PATH = str(Path(__file__).parent / "data" / "comparison")

N = 200  # length of the series
FIRST_TRAIN = 100  # timestamps in the first training window

# Data-generating process: x[t] = 0.75 x[t-1] - 0.25 x[t-2] + z[t] + 0.3 z[t-1].
dgp = ARMA(ar=[1, -0.75, 0.25], ma=[1, 0.3], rg=Generator(PCG64(1)), name="ARMA(2,1)")

constant = Constant(rg=Generator(PCG64(2)))
arma = ARMA(p=2, q=1, rg=Generator(PCG64(3)), name="ARMA21")
ar1 = ARMA(p=1, q=0, rg=Generator(PCG64(4)), name="AR1")
forecasters = [constant, arma, ar1]

# One-step-ahead forecasts from a rolling origin: the training window grows by
# one timestamp at a time, and each window forecasts the next timestamp.
rolling = [
    RollingWindow(
        axis="timestamp",
        train_size=FIRST_TRAIN,
        val_size=0,
        test_size=1,
        step_size=1,
        expanding=True,
    )
]

config = ExperimentConfig(
    general=General(data_path=DATA_PATH),
    generate=Stage(models=[dgp], params={"N": N}),
    train=Stage(models=forecasters, rolling=rolling),
    forecast=Stage(models=forecasters),
    output=Output(metrics=[mae, rmse]),
)


if __name__ == "__main__":
    exp = Experiment(config)
    exp.run()
    print(exp.results_frame()[["model", "feature", "metric", "value"]].round(4))

    # Every pair of forecasters. mean_difference is the mean squared error of
    # model_1 minus that of model_2: negative when model_1 is more accurate.
    columns = ["model_1", "model_2", "n", "mean_difference", "statistic", "p_value"]
    print(exp.diebold_mariano()[columns].round(4))
    # One-sided, against the baseline: is model_1 more accurate than Constant?
    one_sided = exp.diebold_mariano(baseline="Constant", alternative="less")
    print(one_sided[columns].round(4))

    # The model confidence set at level 10%: the models whose MCS p-value is at
    # least 0.1. The bootstrap draws blocks of 10 timestamps on average.
    mcs = exp.model_confidence_set(alpha=0.1, block_size=10, seed=2026)
    print(mcs[["model", "mean_loss", "p_value", "included"]].round(4))
