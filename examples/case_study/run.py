"""Case study: forecast the volatility of a portfolio whose correlation changes.

Two assets follow GARCH(1, 1) processes, and their correlation follows the
DCC of Tse and Tsui (2002) (see `models.DCCPortfolio`). Four forecasters
predict, one day ahead, the volatility of the equally weighted portfolio:

- Historical: the standard deviation of the last 1000 returns;
- RiskMetrics: an exponential smoothing with lambda = 0.94;
- GARCH: a GARCH(1, 1) of the returns of the portfolio, estimated by arch;
- CCC: a GARCH(1, 1) of each asset, with a constant correlation.

The correlation is either constant, so that the CCC is the right model, or
dynamic. Every forecaster is estimated again every day, on the last 1000
days, and forecasts the next one, over 500 days. The oracle, which knows the
process (see `TSbench.TSmodels.Oracle`), forecasts too: its scores are the
floor of those of the forecasters.

A simulation knows the true volatility, so that the forecasts are scored
against it, and also against the squared returns, the proxy that the real
data would give. The script writes in ``results/``:

- ``metrics.csv``: the metrics of every replication, from the experiment,
  the oracle's included;
- ``excess.csv``: the metrics of every forecaster minus those of the oracle,
  in every replication;
- ``comparisons.csv``: the Diebold-Mariano tests of every forecaster against
  the CCC, with the true variance and with its proxy, and against the oracle,
  with the proxy;
- ``mcs.csv``: the model confidence sets, with both;
- ``paths.csv``: the forecasts of the first replication;
- ``failures.csv``: the estimations of the GARCH models that failed, and
  kept the previous parameters (see `models.RobustArchModel`).

Run from the repo root, then make the tables and figures with
``report.py``::

    python examples/case_study/run.py --replications 100 --block 4 --workers 25
    python examples/case_study/report.py

The replications go by blocks: block ``b`` generates replications
``b * block, ..., (b + 1) * block - 1`` with the seed ``SEED + b``, so that
the results do not depend on the number of workers. The results of each block
are saved in ``data/blocks`` as soon as it is done: a run that stops, run
again, does only the blocks left. ``--quick`` runs a small version, to check
the script.
"""

import os

# one thread per worker: the workers run in parallel
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import argparse  # noqa: E402
import time  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from models import (  # noqa: E402
    CCC,
    DCCPortfolio,
    Historical,
    RiskMetrics,
    RobustArchModel,
    qlike_proxy,
)

from TSbench.experiment import (  # noqa: E402
    Experiment,
    ExperimentConfig,
    General,
    Output,
    RollingWindow,
    Stage,
)
from TSbench.TSmodels import Oracle  # noqa: E402
from TSbench.metrics import (  # noqa: E402
    crps_gaussian,
    diebold_mariano,
    log_score_gaussian,
    model_confidence_set,
    pointwise_loss,
    qlike_std,
)

HERE = Path(__file__).parent
RESULTS = HERE / "results"
DATA = HERE / "data"

# (C, A, B) of the GARCH(1, 1) of each asset: unconditional variances 1 and 2.5
MARGINS = [(0.02, 0.08, 0.90), (0.05, 0.05, 0.93)]
R0 = [[1.0, 0.5], [0.5, 1.0]]
# (theta1, theta2) of the correlation
SCENARIOS = {"Constant": (0.0, 0.0), "Dynamic": (0.05, 0.93)}
TRAIN = 1000  # days of each estimation window
TEST = 500  # days forecast
SEED = 2026
MODELS = ["Historical", "RiskMetrics", "GARCH", "CCC"]
BASELINE = "CCC"
# the oracle of each scenario is "Oracle-" and its name, "Oracle" in the results
ORACLE = "Oracle"
ALPHA = 0.1  # level of the model confidence sets
NAMES = ["metrics", "excess", "comparisons", "mcs", "paths", "failures"]


def config(block: int, replications: int, test: int, data: Path) -> ExperimentConfig:
    """The experiment of a block of replications.

    Args:
        block (int): The index of the block, which seeds its replications.
        replications (int): The number of replications of the block.
        test (int): The number of days forecast.
        data (Path): The directory of the datasets of the blocks.

    Returns:
        ExperimentConfig: The experiment.

    """
    generators = [
        DCCPortfolio(MARGINS, R0, theta1=theta1, theta2=theta2, name=name)
        for name, (theta1, theta2) in SCENARIOS.items()
    ]
    forecasters = [Historical(), RiskMetrics(), RobustArchModel(name="GARCH"), CCC()]
    # the oracle of each scenario forecasts its series, and only them
    oracles = [Oracle(generator) for generator in generators]
    # estimate on the last TRAIN days, forecast the next one, move by a day
    rolling = [
        RollingWindow(
            axis="timestamp", train_size=TRAIN, val_size=0, test_size=1, step_size=1
        )
    ]
    return ExperimentConfig(
        general=General(data_path=str(data / f"block{block:03d}")),
        generate=Stage(
            models=generators,
            params={"N": TRAIN + test},
            replications=replications,
            seed=SEED + block,
        ),
        train=Stage(models=forecasters, rolling=rolling),
        forecast=Stage(models=forecasters + oracles),
        output=Output(
            metrics={
                # against the true volatility
                "vol": [qlike_std],
                # against the returns, as with real data
                "returns": [qlike_proxy, log_score_gaussian, crps_gaussian],
            }
        ),
    )


def comparisons(exp: Experiment, offset: int, seed: int):
    """Diebold-Mariano tests and model confidence sets of every replication.

    The loss is the QLIKE of the forecast variance against the true variance,
    which only a simulation knows, and against the squared return, its proxy.
    `Experiment.diebold_mariano` pairs the forecasts of a feature with the
    values of that feature: the forecasts of "vol" with the true volatility
    only. The tests here pair them with the squared returns too, from the
    output data.

    Every forecaster is tested against the CCC, with both targets, and
    against the oracle, with the squared return only: the oracle forecasts
    the true variance, so that its loss against it is 0. The model confidence
    sets hold the four forecasters, not the oracle.

    Args:
        exp (Experiment): The experiment, run.
        offset (int): The index of its first replication.
        seed (int): The seed of the bootstraps of the model confidence sets.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: The tests, and the sets.

    """
    data = exp.get_output_loader().get_df()
    tests, sets = [], []
    rg = np.random.default_rng(seed)
    for ID, (series, replication) in replications_of(exp).items():
        replication += offset
        df = data.xs(ID, level="ID")
        df = df.dropna(subset=[f"vol_{model}" for model in MODELS])
        forecasts = {model: df[f"vol_{model}"].to_numpy() ** 2 for model in MODELS}
        oracle = df[f"vol_{oracle_of(series)}"].to_numpy() ** 2
        targets = {
            "true variance": df["vol"].to_numpy() ** 2,
            "squared return": df["returns"].to_numpy() ** 2,
        }
        for target, y_true in targets.items():
            for model in MODELS:
                if model == BASELINE:
                    continue
                result = diebold_mariano(
                    y_true, forecasts[model], forecasts[BASELINE], loss="qlike"
                )
                tests.append((
                    series, replication, target, model, BASELINE, result.n,
                    result.mean_difference, result.statistic, result.p_value,
                ))
            losses = np.column_stack([
                pointwise_loss(y_true, forecasts[model], loss="qlike")
                for model in MODELS
            ])
            mcs = model_confidence_set(losses, alpha=ALPHA, seed=rg)
            for k, model in enumerate(MODELS):
                sets.append((
                    series, replication, target, model, losses[:, k].mean(),
                    mcs.p_values[k], k in mcs.included,
                ))
        y_true = targets["squared return"]
        for model in MODELS:
            result = diebold_mariano(y_true, forecasts[model], oracle, loss="qlike")
            tests.append((
                series, replication, "squared return", model, ORACLE, result.n,
                result.mean_difference, result.statistic, result.p_value,
            ))
    tests = pd.DataFrame(tests, columns=[
        "series", "replication", "target", "model", "baseline", "n",
        "mean_difference", "statistic", "p_value",
    ])
    sets = pd.DataFrame(sets, columns=[
        "series", "replication", "target", "model", "mean_loss", "p_value",
        "included",
    ])
    return tests, sets


def oracle_of(series: str) -> str:
    """The name of the oracle of a series: "Oracle-" and the name of its scenario."""
    return f"{ORACLE}-{series}"


def replications_of(exp: Experiment) -> dict:
    """The series and the replication of each ID of the experiment."""
    frame = exp.results_frame().drop_duplicates("ID")
    return {
        ID: (series, int(replication))
        for ID, series, replication in frame[["ID", "series", "replication"]].values
    }


def paths(exp: Experiment) -> pd.DataFrame:
    """The true and forecast volatilities and correlations of replication 0."""
    data = exp.get_output_loader().get_df()
    frames = []
    for ID, (series, replication) in replications_of(exp).items():
        if replication != 0:
            continue
        df = data.xs(ID, level="ID").droplevel("dim")
        df = df.dropna(subset=[f"vol_{model}" for model in MODELS])
        columns = ["returns", "vol", "corr", "corr_CCC"]
        columns += [f"vol_{model}" for model in MODELS]
        df = df[columns].reset_index()
        df.insert(0, "series", series)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def evaluate_block(
    exp: Experiment, block: int, replications: int, test: int
) -> dict[str, pd.DataFrame]:
    """The results of the experiment of a block, once run.

    Returns:
        dict[str, pd.DataFrame]: The metrics, the metrics minus those of the
        oracle, the tests, the sets, the failed estimations and, for block 0,
        the paths. The oracles are named "Oracle".

    """
    offset = block * replications
    oracles = {oracle_of(series): ORACLE for series in SCENARIOS}
    metrics = exp.results_frame().replace({"model": oracles})
    metrics["replication"] += offset
    excess = exp.excess_loss().replace({"reference": oracles})
    excess["replication"] += offset
    tests, sets = comparisons(exp, offset, seed=SEED + block)
    # each forecaster is estimated once a day, on every series
    estimations = replications * len(SCENARIOS) * test
    failures = pd.DataFrame(
        [
            (block, str(model), model.failures,
             estimations * len(getattr(model, "assets", [model])))
            for model in exp.train.models
            if hasattr(model, "failures")
        ],
        columns=["block", "model", "failures", "estimations"],
    )
    results = {
        "metrics": metrics, "excess": excess, "comparisons": tests, "mcs": sets,
        "failures": failures,
    }
    if block == 0:
        results["paths"] = paths(exp)
    return results


def block_file(directory: Path, block: int, name: str) -> Path:
    return directory / f"block{block:03d}-{name}.csv"


def run_block(
    block: int, replications: int, test: int, data: Path, directory: Path
) -> dict[str, pd.DataFrame]:
    """Run the experiment of a block, compare its forecasts, and save them.

    The results go to ``directory``, the failed estimations last: a block
    with that file is done.

    Returns:
        dict[str, pd.DataFrame]: The results, as `evaluate_block` gives them.

    """
    exp = Experiment(config(block, replications, test, data))
    exp.run()
    results = evaluate_block(exp, block, replications, test)
    directory.mkdir(parents=True, exist_ok=True)
    for name in sorted(results, key=lambda name: name == "failures"):
        results[name].to_csv(block_file(directory, block, name), index=False)
    return results


def load_block(directory: Path, block: int) -> dict[str, pd.DataFrame]:
    """The results of a block that a previous run saved."""
    return {
        name: pd.read_csv(block_file(directory, block, name))
        for name in NAMES
        if block_file(directory, block, name).exists()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--replications", type=int, default=100)
    parser.add_argument("--block", type=int, default=5,
                        help="replications of a block (default 5)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--test", type=int, default=TEST,
                        help=f"days forecast (default {TEST})")
    parser.add_argument("--data", type=Path, default=None,
                        help="directory of the datasets and of the results of "
                             "the blocks (default data/)")
    parser.add_argument("--results", type=Path, default=None,
                        help="directory of the results (default results/)")
    parser.add_argument("--quick", action="store_true",
                        help="2 replications of 20 days, to check the script")
    args = parser.parse_args()
    if args.quick:
        args.replications, args.block, args.test = 2, 1, 20
    # a quick run keeps the results of the study
    if args.data is None:
        args.data = DATA / "quick" if args.quick else DATA
    if args.results is None:
        args.results = args.data / "results" if args.quick else RESULTS
    if args.replications % args.block:
        parser.error("--replications must be a multiple of --block")

    blocks = range(args.replications // args.block)
    directory = args.data / "blocks" / f"{args.block}x{args.test}"
    outputs, failed = {}, {}
    for block in blocks:
        if block_file(directory, block, "failures").exists():
            outputs[block] = load_block(directory, block)
    if outputs:
        print(f"{len(outputs)} blocks done before, in {directory}")
    start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(run_block, block, args.block, args.test, args.data,
                        directory): block
            for block in blocks
            if block not in outputs
        }
        for future in as_completed(futures):
            block = futures[future]
            try:
                outputs[block] = future.result()
            except Exception as error:
                failed[block] = error
                print(f"block {block} failed: {error!r}", flush=True)
            else:
                print(f"block {block} done, {len(outputs)}/{len(blocks)} after "
                      f"{time.time() - start:.0f} s", flush=True)
    if failed:
        sys.exit(
            f"blocks {sorted(failed)} failed. Run again to retry them: the "
            f"others are kept in {directory}."
        )

    args.results.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        frames = [outputs[block][name] for block in blocks if name in outputs[block]]
        pd.concat(frames, ignore_index=True).to_csv(
            args.results / f"{name}.csv", index=False
        )
    failures = pd.concat([outputs[block]["failures"] for block in blocks])
    totals = failures.groupby("model")[["failures", "estimations"]].sum()
    for model, row in totals.iterrows():
        print(f"{model}: {row['failures']} failed estimations out of "
              f"{row['estimations']}, which kept the previous parameters")
    print(f"results in {args.results}")


if __name__ == "__main__":
    main()
