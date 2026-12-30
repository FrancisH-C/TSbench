"""Volatility forecasts of arch models, scored against the true volatility.

The data-generating process is a GJR-GARCH with Student t errors, which
``ArchModel`` simulates with the package arch. Three forecasters of arch are
trained on each replication:

- a GARCH with normal errors, which misses the asymmetry and the fat tails;
- an EGARCH with normal errors, whose forecasts of more than one step are
  simulated;
- the GJR-GARCH with t errors, the specification of the process.

A simulated series comes with its conditional standard deviation, ``vol``:
the forecasts of the volatility are scored against it, by QLIKE of the
variances, which a real series cannot give.

It needs arch::

    pip install 'TSbench[arch]'

Run from the repo root::

    python examples/experiments/volatility.py
"""

from pathlib import Path

from numpy.random import PCG64, Generator

from TSbench.experiment import Experiment, ExperimentConfig, General, Output, Stage
from TSbench.metrics import crps_gaussian, mae, qlike_std
from TSbench.TSmodels import ArchModel

DATA_PATH = str(Path(__file__).parent / "data" / "volatility")

N = 1000  # length of each generated series
HOLDOUT = 20  # last HOLDOUT points are forecast and scored
TRAIN_END = N - HOLDOUT
REPLICATIONS = 30

# Data-generating process: a GJR-GARCH(1, 1, 1) with t errors with 7 degrees
# of freedom, whose negative returns raise the variance more than positive ones.
dgp = ArchModel(
    o=1,
    dist="t",
    coef={
        "mu": 0.05,
        "omega": 0.05,
        "alpha[1]": 0.03,
        "gamma[1]": 0.12,
        "beta[1]": 0.88,
        "nu": 7.0,
    },
    name="GJR-t-process",
)

forecasters = [
    ArchModel(name="GARCH-N"),
    ArchModel(
        vol="egarch", o=1, method="simulation", rg=Generator(PCG64(1)), name="EGARCH-N"
    ),
    ArchModel(o=1, dist="t", name="GJR-t"),
]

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
    # the returns are scored as Gaussian forecasts, with the forecast "vol"
    output=Output(metrics={"returns": [crps_gaussian], "vol": [qlike_std, mae]}),
)


if __name__ == "__main__":
    exp = Experiment(config)
    exp.run()
    # mean of each metric over the replications, with its standard error
    print(exp.summary().round(4))

    # The forecasters are scored on the same replications: compare their QLIKE
    # replication by replication.
    frame = exp.results_frame()
    qlike = frame[frame["metric"] == "qlike_std"].pivot(
        index="replication", columns="model", values="value"
    )
    for model in ("GARCH-N", "EGARCH-N"):
        difference = qlike[model] - qlike["GJR-t"]
        se = difference.std(ddof=1) / len(difference) ** 0.5
        print(
            f"QLIKE of {model} minus GJR-t: {difference.mean():.4f} (se {se:.4f})"
        )
